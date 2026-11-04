"""Decode GQA kernel with 2-stage pipelining."""

import math
import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream

from utils.config import GQADecodeConfig

LOG2_E = 1.44269504089


class GQADecodeNonSplitKV:
    def __init__(self, config: GQADecodeConfig):
        self._validate_config(config)
        self.group_size = config.group_size
        self.tile_q = config.tile_q
        self.tile_k = config.tile_k
        self.head_dim = config.head_dim
        self.num_stages = config.num_stages
        self.num_warps = config.num_warps
        self.dtype = config.dtype

    def _validate_config(self, config: GQADecodeConfig) -> None:
        assert (
            config.tile_q == config.num_warps * 16
        ), f"expected tile_q == (num_warps*16), got tile_q={config.tile_q}"
        assert (
            config.group_size <= config.tile_q
        ), f"expected group_size <= (num_warps*16), got group_size={config.group_size}"
        assert config.head_dim in (64, 128, 192, 256)
        assert config.num_stages == 2
        assert config.num_warps in (1, 2, 4, 8)
        assert config.dtype in (cute.Float16, cute.BFloat16), "unsupported dtype"
        assert (
            config.num_stages * config.tile_k * config.head_dim * 2
            + config.tile_q * config.head_dim
        ) * 2 <= 101_376, "config exceeds max shared memory allocation (99 KiB)"

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k_cache: cute.Tensor,
        v_cache: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        o: cute.Tensor,
        cache_seqlens: cute.Tensor,
        stream: CUstream,
    ):
        mma_inst = (16, 8, 16)
        mma_tile = (self.num_warps, 1, 1)
        num_threads = self.num_warps * 32

        thr_per_head_dim = math.gcd(self.head_dim // 8, num_threads)
        g2s_copy_atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(), self.dtype, num_bits_per_copy=128
        )
        g2s_tiled_copy_thr = cute.make_ordered_layout(
            (num_threads // thr_per_head_dim, thr_per_head_dim), (1, 0)
        )
        g2s_tiled_copy = cute.make_tiled_copy_tv(
            g2s_copy_atom,
            g2s_tiled_copy_thr,
            cute.make_ordered_layout((1, 8), order=(1, 0)),
        )
        kv_update_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.dtype, num_bits_per_copy=128
        )
        kv_update_tv = cute.make_layout(
            ((thr_per_head_dim, num_threads // thr_per_head_dim), 8),
            stride=((8, 0), 1),
        )
        kv_update_tiled_copy = cute.make_tiled_copy(
            kv_update_atom,
            kv_update_tv,
            (1, thr_per_head_dim * 8),
        )
        swizzle = cute.make_swizzle(b=3, m=3, s=3)
        sQKV_atom = cute.make_composed_layout(
            swizzle,
            0,
            outer=cute.make_ordered_layout((8, 64), order=(1, 0)),
        )
        sQ = cute.tile_to_shape(sQKV_atom, (self.tile_q, self.head_dim), order=(1, 0))
        sKV = cute.tile_to_shape(
            sQKV_atom, (self.tile_k, self.head_dim, self.num_stages), order=(1, 0, 2)
        )
        mma_op = cute.nvgpu.warp.MmaF16BF16Op(self.dtype, cute.Float32, mma_inst)
        tiled_mma = cute.make_tiled_mma(
            mma_op,
            mma_tile,
            permutation_mnk=(
                mma_inst[0] * mma_tile[0],
                mma_inst[1] * 2,  # to match LdMatrix(m=16, n=16) inst.
                mma_inst[2] * mma_tile[2],
            ),
        )
        grid_dims = (
            q.shape[0],  # batch size
            k.shape[2],  # num. KV heads
            1,
        )
        block_dims = (num_threads, 1, 1)
        self.kernel(
            q,
            k_cache,
            v_cache,
            k,
            v,
            o,
            cache_seqlens,
            sQ,
            sKV,
            g2s_tiled_copy,
            g2s_tiled_copy,
            kv_update_tiled_copy,
            tiled_mma,
        ).launch(grid=grid_dims, block=block_dims, stream=stream)

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mK_cache: cute.Tensor,
        mV_cache: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        cache_seqlens: cute.Tensor,
        sQ_layout: cute.ComposedLayout,
        sKV_layout: cute.ComposedLayout,
        tiled_copy_Q: cute.TiledCopy,
        tiled_copy_KV: cute.TiledCopy,
        tiled_copy_kv_update: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        tiler = (self.tile_q, self.tile_k, self.head_dim)
        coord = (0, None, 0)

        gQ = cute.local_tile(
            mQ[bidx, bidy, None, None], tiler=tiler, coord=coord, proj=(1, None, 1)
        )
        gK_cache = cute.local_tile(
            mK_cache[bidx, None, bidy, None],
            tiler=tiler,
            coord=coord,
            proj=(None, 1, 1),
        )
        gV_cache = cute.local_tile(
            mV_cache[bidx, None, bidy, None],
            tiler=tiler,
            coord=coord,
            proj=(None, 1, 1),
        )
        gO = cute.local_tile(
            mO[bidx, bidy, None, None], tiler=tiler, coord=coord, proj=(1, None, 1)
        )
        gK_new = mK[bidx, None, bidy, None]
        gV_new = mV[bidx, None, bidy, None]
        cache_seqlen = cache_seqlens[bidx]

        @cute.struct
        class SharedStorageQKV:
            q: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(sQ_layout)], 16
            ]
            k: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(sKV_layout)], 16
            ]
            v: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(sKV_layout)], 16
            ]

        smem_alloc = cutlass.memory.SmemAllocator()
        smem = smem_alloc.allocate(SharedStorageQKV.size_in_bytes(), byte_alignment=16)
        sQ = SharedStorageQKV(smem).q.get_tensor(sQ_layout)
        sK = SharedStorageQKV(smem).k.get_tensor(sKV_layout)
        sV = SharedStorageQKV(smem).v.get_tensor(sKV_layout)
        sVt = cute.composition(
            sV,
            cute.make_ordered_layout(
                (self.head_dim, self.tile_k, self.num_stages), order=(1, 0, 2)
            ),
        )

        # print(f"\tgQ: {gQ}")
        # print(f"\tgK_cache: {gK_cache}")
        # print(f"\tgV_cache: {gV_cache}")
        # print(f"\tgK_new: {gK_new}")
        # print(f"\tgV_new: {gV_new}")
        # print(f"\tgO: {gO}\n")
        # print(f"\tsQ: {sQ}")
        # print(f"\tsK: {sK}")
        # print(f"\tsV: {sV}")
        # print(f"\tsVt: {sVt}\n")

        # G2S copy slices
        tQ = tiled_copy_Q.get_slice(tidx)
        tK = tV = tiled_copy_KV.get_slice(tidx)
        cQ = cute.make_identity_tensor((tiler[0], tiler[2]))
        m_cKV = cute.make_identity_tensor(mK_cache[bidx, None, bidy, None].shape)
        g_cKV = cute.local_tile(m_cKV, tiler=tiler, coord=coord, proj=(None, 1, 1))
        g_cKV_new = cute.make_identity_tensor((tiler[1], tiler[2]))
        tQgQ = tQ.partition_S(gQ)
        tQcQ = tQ.partition_S(cQ)
        tKgK = tK.partition_S(gK_cache)
        tKVcKV = tK.partition_S(g_cKV)
        tVgV = tV.partition_S(gV_cache)
        tQsQ = tQ.partition_D(sQ)
        tKsK = tK.partition_D(sK)
        tVsV = tV.partition_D(sV)

        # cache update copy slices
        tKV_new = tiled_copy_kv_update.get_slice(tidx)
        tK_new_gK_new = tKV_new.partition_S(gK_new)
        tK_new_gK_new = cute.make_tensor(tK_new_gK_new.iterator.align(16), tK_new_gK_new.layout)
        tV_new_gV_new = tKV_new.partition_S(gV_new)
        tV_new_gV_new = cute.make_tensor(tV_new_gV_new.iterator.align(16), tV_new_gV_new.layout)
        tcKV_new = tK.partition_S(g_cKV_new)  # dst partitioning
        tcKV_new_pred = cute.make_rmem_tensor(
            (1, cute.size(tK_new_gK_new, mode=[2])), dtype=cute.Boolean
        )
        tcKV_new_pred.fill(False)

        # MMA slices
        thr_mma = tiled_mma.get_slice(tidx)
        tPsQ = thr_mma.partition_A(sQ)
        tPsK = thr_mma.partition_B(sK)
        tPsP = thr_mma.partition_shape_C((self.tile_q, self.tile_k))
        cP = cute.make_identity_tensor((self.tile_q, self.tile_k))
        cV = cute.make_identity_tensor((self.head_dim, self.tile_k))
        cO = cute.make_identity_tensor((self.tile_q, self.head_dim))
        tPcP = thr_mma.partition_C(cP)
        tOgO = thr_mma.partition_C(gO)
        tOcO = thr_mma.partition_C(cO)
        tOsV = thr_mma.partition_B(sVt)
        tPrQ = thr_mma.make_fragment_A(tPsQ)
        tPrK = thr_mma.make_fragment_B(tPsK[None, None, None, 0])
        tPrP = thr_mma.make_fragment_C(tPsP)
        tOrV = thr_mma.make_fragment_B(tOsV[None, None, None, 0])
        tOrO = thr_mma.make_fragment_C(tOgO)
        tOrO.fill(0.0)

        # S2R copy slices
        s2r_copy_atom_QK = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
            self.dtype,
        )
        s2r_copy_atom_V = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
            self.dtype,
        )
        s2r_tiled_copy_Q = cute.make_tiled_copy_A(s2r_copy_atom_QK, tiled_mma)
        s2r_tiled_copy_K = cute.make_tiled_copy_B(s2r_copy_atom_QK, tiled_mma)
        s2r_tiled_copy_V = cute.make_tiled_copy_B(s2r_copy_atom_V, tiled_mma)
        tsQ = s2r_tiled_copy_Q.get_slice(tidx)
        tsK = s2r_tiled_copy_K.get_slice(tidx)
        tsV = s2r_tiled_copy_V.get_slice(tidx)
        tPsQ_copy = tsQ.partition_S(sQ)
        tPsK_copy = tsK.partition_S(sK)
        tOsV_copy = tsV.partition_S(sVt)
        tPrQ_copy = tsQ.retile(tPrQ)
        tPrK_copy = tsK.retile(tPrK)
        tOrV_copy = tsV.retile(tOrV)

        row_max = cute.make_rmem_tensor(
            (cute.size(tPrP, mode=[0, 1]), cute.size(tPrP, mode=[1])),
            dtype=cute.Float32,
        )
        row_max_prev = cute.make_rmem_tensor(
            (cute.size(tPrP, mode=[0, 1]), cute.size(tPrP, mode=[1])),
            dtype=cute.Float32,
        )
        denom = cute.make_rmem_tensor(
            (cute.size(tPrP, mode=[0, 1]), cute.size(tPrP, mode=[1])),
            dtype=cute.Float32,
        )
        log2_softmax_scale = cute.Float32(
            LOG2_E * cute.math.rsqrt(cute.Float32(self.head_dim))
        )
        row_max.fill(-cute.Float32.inf)
        denom.fill(0.0)

        kv_tile_idx = 0
        kv_tiles_total = cute.ceil_div(cache_seqlen + 1, tiler[1])
        local_new_pos = cache_seqlen % tiler[1]  # local pos. of new kv

        # cache append
        thr_segment = 0
        for i in cutlass.range_constexpr(tcKV_new.shape[1]):
            m, _ = tcKV_new[(0, 0), i, 0]
            if m == local_new_pos:
                thr_segment = i
                tcKV_new_pred.fill(True)
        cute.copy(
            tiled_copy_kv_update,
            tK_new_gK_new[None, 0, None],
            tKgK[None, thr_segment, None, kv_tiles_total - 1],
            pred=tcKV_new_pred,
        )
        cute.copy(
            tiled_copy_kv_update,
            tV_new_gV_new[None, 0, None],
            tVgV[None, thr_segment, None, kv_tiles_total - 1],
            pred=tcKV_new_pred,
        )

        # G2S copy predications
        tQcQ_pred = cute.make_rmem_tensor(
            (1, tQcQ[0, None, None].shape), dtype=cute.Boolean
        )
        tKVcKV_pred = cute.make_rmem_tensor(
            (1, tKVcKV[0, None, None, 0].shape), dtype=cute.Boolean
        )
        for i in cutlass.range_constexpr(tQcQ_pred.shape[1][0]):
            for j in cutlass.range_constexpr(tQcQ_pred.shape[1][1]):
                m, _ = tQcQ[(0, 0), i, j]
                tQcQ_pred[0, (i, j)] = m < self.group_size
        for i in cutlass.range_constexpr(tKVcKV_pred.shape[1][0]):
            for j in cutlass.range_constexpr(tKVcKV_pred.shape[1][1]):
                m, _ = tKVcKV[(0, 0), i, j, kv_tiles_total - 1]  # last tile predication
                tKVcKV_pred[0, (i, j)] = m <= cache_seqlen

        # R2G copy predications
        tOcO_pred = cute.make_rmem_tensor(
            (tOcO[(0, None), None, None].shape), dtype=cute.Boolean
        )
        for i in cutlass.range_constexpr(tOcO_pred.shape[0]):
            for j in cutlass.range_constexpr(tOcO_pred.shape[1]):
                for k in cutlass.range_constexpr(tOcO_pred.shape[2]):
                    m, _ = tOcO[(0, i), j, k]
                    tOcO_pred[i, j, k] = m < self.group_size

        tVsV.fill(0.0)
        cute.copy(tiled_copy_Q, tQgQ, tQsQ, pred=tQcQ_pred)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        cute.copy(s2r_tiled_copy_Q, tPsQ_copy, tPrQ_copy)

        read_stage, write_stage = 0, 1
        if kv_tiles_total > 1:  # no predication
            cute.copy(
                tiled_copy_KV,
                tKgK[None, None, None, kv_tile_idx],
                tKsK[None, None, None, 0],
            )
            cute.copy(
                tiled_copy_KV,
                tVgV[None, None, None, kv_tile_idx],
                tVsV[None, None, None, 0],
            )
        else:
            cute.copy(
                tiled_copy_KV,
                tKgK[None, None, None, kv_tile_idx],
                tKsK[None, None, None, 0],
                pred=tKVcKV_pred,
            )
            cute.copy(
                tiled_copy_KV,
                tVgV[None, None, None, kv_tile_idx],
                tVsV[None, None, None, 0],
                pred=tKVcKV_pred,
            )
        kv_tile_idx += 1
        cute.arch.cp_async_commit_group()

        # mainloop
        for j in range(kv_tiles_total):
            tPrP.fill(0.0)

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            remaining = kv_tiles_total - kv_tile_idx
            if remaining > 1:
                cute.copy(
                    tiled_copy_KV,
                    tKgK[None, None, None, kv_tile_idx],
                    tKsK[None, None, None, write_stage],
                )
                cute.copy(
                    tiled_copy_KV,
                    tVgV[None, None, None, kv_tile_idx],
                    tVsV[None, None, None, write_stage],
                )
            elif remaining == 1:
                cute.copy(
                    tiled_copy_KV,
                    tKgK[None, None, None, kv_tile_idx],
                    tKsK[None, None, None, write_stage],
                    pred=tKVcKV_pred,
                )
                cute.copy(
                    tiled_copy_KV,
                    tVgV[None, None, None, kv_tile_idx],
                    tVsV[None, None, None, write_stage],
                    pred=tKVcKV_pred,
                )
            cute.arch.cp_async_commit_group()
            # P = QK^T
            cute.copy(
                s2r_tiled_copy_K, tPsK_copy[None, None, None, read_stage], tPrK_copy
            )
            cute.gemm(tiled_mma, tPrP, tPrQ, tPrK, tPrP)

            if remaining == 0:
                for m in cutlass.range_constexpr(cute.size(tPcP)):
                    _, col = tPcP[m]  # in (Tile K, Tile Q) coord-space, need to convert
                    if col + j * self.tile_k > cache_seqlen:
                        tPrP[m] = -cute.Float32.inf

            row_max_prev.store(row_max.load())
            for mma_m in cutlass.range_constexpr(cute.size(row_max, mode=[1])):  # MMA_M
                for frg_m in cutlass.range_constexpr(
                    cute.size(row_max, mode=[0])
                ):  # Frg_M
                    thr_row = tPrP[(None, frg_m), mma_m, None]
                    thr_max = thr_row.load().reduce(
                        cute.ReductionOp.MAX,
                        row_max_prev[frg_m, mma_m],
                        reduction_profile=0,
                    )
                    row_max[frg_m, mma_m] = cute.arch.warp_reduction(
                        thr_max, cute.math.max, threads_in_group=4
                    )
                    thr_row.store(
                        cute.math.exp2(
                            thr_row.load() * log2_softmax_scale
                            - row_max[frg_m, mma_m] * log2_softmax_scale
                        )
                    )
                    denom_norm = cute.math.exp2(
                        (row_max_prev[frg_m, mma_m] - row_max[frg_m, mma_m])
                        * log2_softmax_scale
                    )
                    thr_sum = thr_row.load().reduce(
                        cute.ReductionOp.ADD,
                        0.0,
                        reduction_profile=0,
                    )
                    denom[frg_m, mma_m] = (
                        denom_norm * denom[frg_m, mma_m] + thr_sum
                    )  # defer warp-level sum

                    o_row = tOrO[(None, frg_m), mma_m, None]
                    o_row.store(o_row.load() * denom_norm)
            tPrP_conv = cute.make_rmem_tensor_like(tPrP, dtype=self.dtype)
            tPrP_conv.store(tPrP.load().to(self.dtype))
            tPrP_lt = cute.logical_divide(tPrP.layout, (None, None, 2))
            tOrP = cute.make_tensor(
                tPrP_conv.iterator,
                cute.make_layout(
                    shape=(
                        (tPrP_lt.shape[0], tPrP_lt.shape[2][0]),
                        tPrP_lt.shape[1],
                        tPrP_lt.shape[2][1],
                    ),
                    stride=(
                        (tPrP_lt.stride[0], tPrP_lt.stride[2][0]),
                        tPrP_lt.stride[1],
                        tPrP_lt.stride[2][1],
                    ),
                ),
            )
            # O = PV
            cute.copy(
                s2r_tiled_copy_V, tOsV_copy[None, None, None, read_stage], tOrV_copy
            )
            cute.gemm(tiled_mma, tOrO, tOrP, tOrV, tOrO)

            write_stage = read_stage
            read_stage = (read_stage + 1) % self.num_stages
            kv_tile_idx += 1

        for mma_m in cutlass.range_constexpr(cute.size(tOgO, mode=[1])):
            for frg_m in cutlass.range_constexpr(cute.size(tOgO, mode=[0, 1])):
                denom_final = cute.arch.warp_reduction(
                    denom[frg_m, mma_m], cute.math.add, threads_in_group=4
                )
                thr_row = tOrO[(None, frg_m), mma_m, None]
                thr_row.store(thr_row.load() * cute.math.rcp(denom_final))
        tOrO_conv = cute.make_rmem_tensor_like(tOrO, dtype=self.dtype)
        tOrO_conv.store(tOrO.load().to(self.dtype))
        r2g_copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(),
            self.dtype,
            num_bits_per_copy=(2 * self.dtype.width),
        )
        cute.copy(r2g_copy_atom, tOrO_conv, tOgO, pred=tOcO_pred)
