"""Decode GQA split-KV kernel with 2-stage pipelining + paged KV cache support."""

import math
import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream

from utils.config import GQADecodeConfig

LOG2_E = 1.44269504089


class GQADecodeSplitKVPaged:
    def __init__(self, config: GQADecodeConfig):
        self._validate_config(config)
        self.group_size = config.group_size
        self.tile_q = config.tile_q
        self.tile_k = config.tile_k
        self.head_dim = config.head_dim
        self.num_stages = config.num_stages
        self.num_warps = config.num_warps
        self.dtype = config.dtype
        self.num_splits = config.num_splits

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
        assert config.num_splits  # TODO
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
        block_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        workspace: cute.Tensor,
        lse_workspace: cute.Tensor,
        # stream: CUstream,
    ):
        is_block_divisible = (
            k_cache.shape[1] % self.tile_k == 0 and v_cache.shape[1] % self.tile_k == 0
        )
        assert is_block_divisible, f"block size must be a multiple of KV tiler size"
        mma_inst = (16, 8, 16)
        mma_tile = (self.num_warps, 1, 1)
        num_threads = self.num_warps * 32

        g2s_copy_atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(), self.dtype, num_bits_per_copy=128
        )
        # TODO: hardcoded for head_dim=64
        g2s_copy_tv_lt = cute.make_layout(shape=((8, 16), 8), stride=((128, 1), 16))
        g2s_tiled_copy = cute.make_tiled_copy(
            g2s_copy_atom, g2s_copy_tv_lt, tiler_mn=(16, 64)
        )
        lse_copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(),
            copy_internal_type=cute.Float32,
            num_bits_per_copy=cute.Float32.width,
        )
        lse_copy_tv_lt = cute.make_layout(shape=((4, 8, 4), 2), stride=((0, 1, 16), 8))
        lse_tiled_copy = cute.make_tiled_copy(
            lse_copy_atom, lse_copy_tv_lt, tiler_mn=(64,)
        )
        base_sQKV_layout = cute.make_composed_layout(
            inner=cute.make_swizzle(3, 3, 3),
            outer=cute.make_ordered_layout((8, 64), order=(1, 0)),
            offset=0,
        )
        sQ_layout = cute.tile_to_shape(
            base_sQKV_layout, (self.tile_q, self.head_dim), order=(1, 0)
        )
        sKV_layout = cute.tile_to_shape(
            base_sQKV_layout,
            (self.tile_k, self.head_dim, self.num_stages),
            order=(1, 0, 2),
        )
        tiled_mma = cute.make_tiled_mma(
            cute.nvgpu.warp.MmaF16BF16Op(self.dtype, cute.Float32, mma_inst),
            atom_layout_mnk=mma_tile,
            permutation_mnk=(
                mma_inst[0] * mma_tile[0],
                mma_inst[1] * 2,  # to match LdMatrix(m=16, n=16) inst.
                mma_inst[2] * mma_tile[2],
            ),
        )
        attn_grid_dim = (
            q.shape[0],
            k.shape[2],
            self.num_splits,
        )  # (batch, KV head, KV split)
        attn_block_dim = (num_threads, 1, 1)
        self.attn_kernel(
            q,
            k_cache,
            v_cache,
            k,
            v,
            workspace,
            lse_workspace,
            block_table,
            cache_seqlens,
            sQ_layout,
            sKV_layout,
            g2s_tiled_copy,
            lse_tiled_copy,
            tiled_mma,
        ).launch(grid=attn_grid_dim, block=attn_block_dim)

        # --- reduction kernel ---
        reduce_copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            copy_internal_type=cute.Float32,
            num_bits_per_copy=cute.Float32.width * 4,
            load_cache_mode=cute.nvgpu.LoadCacheMode.STREAMING,
        )
        reduce_tiled_copy = cute.make_tiled_copy_tv(
            reduce_copy_atom,
            thr_layout=cute.make_ordered_layout(
                (self.group_size, self.head_dim // 4), order=(1, 0)
            ),
            val_layout=cute.make_ordered_layout((1, 4), order=(1, 0)),
        )
        lse_tiled_copy = cute.make_tiled_copy(
            atom=cute.make_copy_atom(
                cute.nvgpu.CopyG2ROp(),
                copy_internal_type=cute.Float32,
                num_bits_per_copy=cute.Float32.width,
                load_cache_mode=cute.nvgpu.LoadCacheMode.STREAMING,
            ),
            # TODO: hardcoded for head_dim=64, num_splits=4
            layout_tv=cute.make_layout(((16, 8), 4), stride=((0, 4), 1)),
            tiler_mn=(4, 8),
        )
        reduce_grid_dim = (q.shape[0], k.shape[2], 1)  # (batch, KV head, 1)
        reduce_block_dim = (self.head_dim // 4 * self.group_size, 1, 1)
        self.reduce_kernel(
            o,
            workspace,
            lse_workspace,
            reduce_tiled_copy,
            lse_tiled_copy,
        ).launch(grid=reduce_grid_dim, block=reduce_block_dim)

    @cute.kernel
    def attn_kernel(
        self,
        mQ: cute.Tensor,
        mK_cache: cute.Tensor,
        mV_cache: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        workspace: cute.Tensor,
        lse_workspace: cute.Tensor,
        block_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        sQ_layout: cute.ComposedLayout,
        sKV_layout: cute.ComposedLayout,
        g2s_tiled_copy: cute.TiledCopy,
        lse_tiled_copy: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        tiler = (self.tile_q, self.tile_k, self.head_dim)

        g_workspace = workspace[bidx, bidy, bidz, None, None]
        g_lse_workspace = lse_workspace[bidx, bidy, bidz, None]
        cache_seqlen = cache_seqlens[bidx]
        tiles_per_block = mK_cache.shape[1] // self.tile_k

        num_tiles = cute.ceil_div(cache_seqlen, tiler[1])
        tiles_per_split = num_tiles // self.num_splits
        remaining_tiles_per_split = num_tiles % self.num_splits
        kv_tiles_total = tiles_per_split + (
            1 if bidz < remaining_tiles_per_split else 0
        )

        tile_start = bidz * tiles_per_split + min(bidz, remaining_tiles_per_split)
        tile_end = tile_start + kv_tiles_total - 1
        thr_QKV = g2s_tiled_copy.get_slice(tidx)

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

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(SharedStorageQKV.size_in_bytes(), byte_alignment=16)
        sQ = SharedStorageQKV(storage).q.get_tensor(sQ_layout)
        sK = SharedStorageQKV(storage).k.get_tensor(sKV_layout)
        sV = SharedStorageQKV(storage).v.get_tensor(sKV_layout)
        sVt = cute.composition(
            sV,
            cute.make_ordered_layout(
                (self.head_dim, self.tile_k, self.num_stages), order=(1, 0, 2)
            ),
        )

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

        # MMA fragments: QK^T
        thr_mma = tiled_mma.get_slice(tidx)
        tPsQ = thr_mma.partition_A(sQ)
        tPsK = thr_mma.partition_B(sK)
        tPsP = thr_mma.partition_shape_C((tiler[0], tiler[1]))
        tPrQ = thr_mma.make_fragment_A(tPsQ)
        tPrK = thr_mma.make_fragment_B(tPsK[None, None, None, 0])
        tPrP = thr_mma.make_fragment_C(tPsP)

        # MMA fragments: PV
        tOsV = thr_mma.partition_B(sVt)
        tOrV = thr_mma.make_fragment_B(tOsV[None, None, None, 0])
        tOgO = thr_mma.partition_C(g_workspace)
        tOrO = thr_mma.make_fragment_C(tOgO)
        tOrO.fill(0.0)

        # S2R copy fragments
        thr_Q = s2r_tiled_copy_Q.get_slice(tidx)
        thr_K = s2r_tiled_copy_K.get_slice(tidx)
        thr_V = s2r_tiled_copy_V.get_slice(tidx)
        tPsQ_copy = thr_Q.partition_S(sQ)
        tPsK_copy = thr_K.partition_S(sK)
        tPrQ_copy = thr_Q.retile(tPrQ)
        tPrK_copy = thr_K.retile(tPrK)

        tOsV_copy = thr_V.partition_S(sVt)
        tOrV_copy = thr_V.retile(tOrV)

        # predications
        cQO = cute.make_identity_tensor((tiler[0], tiler[2]))
        cKV = cute.make_identity_tensor((tiler[1], tiler[2]))  # tile-local coordinates
        cP = cute.make_identity_tensor((tiler[0], tiler[1]))  # (tile_q, tile_k)
        tQcQ = thr_QKV.partition_S(cQO)
        tKVcKV = thr_QKV.partition_S(cKV)
        tPcP = thr_mma.partition_C(cP)
        tOcO = thr_mma.partition_C(cQO)
        tQpQ = cute.make_rmem_tensor(
            (1, tQcQ.shape[1], tQcQ.shape[2]), dtype=cute.Boolean
        )
        tOpO = cute.make_rmem_tensor(
            (tOcO.shape[0][1], tOcO.shape[1], tOcO.shape[2]), dtype=cute.Boolean
        )
        tKVpKV = cute.make_rmem_tensor(
            (1, tKVcKV.shape[1], tKVcKV.shape[2]), dtype=cute.Boolean
        )
        for i in cutlass.range_constexpr(tQcQ.shape[1]):
            m, _ = tQcQ[0, i, 0]
            tQpQ[0, i, 0] = m < self.group_size
        for i in cutlass.range_constexpr(tKVcKV.shape[1]):
            m, _ = tKVcKV[0, i, 0]
            token = tile_end * tiler[1] + m
            tKVpKV[0, i, 0] = token < cache_seqlen
        for i in cutlass.range_constexpr(tOcO.shape[0][1]):
            for j in cutlass.range_constexpr(tOcO.shape[1]):
                m, _ = tOcO[(0, i), j, 0]
                for k in cutlass.range_constexpr(tOcO.shape[2]):
                    tOpO[i, j, k] = m < self.group_size

        # one-time query load
        gQ = cute.local_tile(
            mQ[bidx, bidy, None, None],
            tiler=tiler,
            coord=(0, None, 0),
            proj=(1, None, 1),
        )
        tQgQ = thr_QKV.partition_S(gQ)
        tQsQ = thr_QKV.partition_D(sQ)
        cute.copy(g2s_tiled_copy, tQgQ, tQsQ, pred=tQpQ)
        cute.arch.cp_async_commit_group()

        @cute.jit
        def copy_kv_tile(
            bidx: int,
            bidy: int,
            tiler: tuple,
            tile: int,
            pipe: int,
            tiles_per_block: int,
            mK_cache: cute.Tensor,
            mV_cache: cute.Tensor,
            sK: cute.Tensor,
            sV: cute.Tensor,
            block_table: cute.Tensor,
            tiled_copy_slice: cute.ThrCopy,
            tiled_copy: cute.TiledCopy,
            kv_pred: cute.Tensor | None = None,
        ):  # unfortunately need to pass in all these args.
            log_block = tile // tiles_per_block
            phys_block = block_table[bidx, log_block]
            inner_tile = tile % tiles_per_block
            kv_coord = (0, inner_tile, 0)
            gK = cute.local_tile(
                mK_cache[phys_block, None, bidy, None],
                tiler=tiler,
                coord=kv_coord,
                proj=(None, 1, 1),
            )
            gV = cute.local_tile(
                mV_cache[phys_block, None, bidy, None],
                tiler=tiler,
                coord=kv_coord,
                proj=(None, 1, 1),
            )
            tKgK = tiled_copy_slice.partition_S(gK)
            tKsK = tiled_copy_slice.partition_D(sK)
            tVgV = tiled_copy_slice.partition_S(gV)
            tVsV = tiled_copy_slice.partition_D(sV)

            if kv_pred is None:
                cute.copy(tiled_copy, tKgK, tKsK[None, None, None, pipe])
                cute.arch.cp_async_commit_group()
                cute.copy(tiled_copy, tVgV, tVsV[None, None, None, pipe])
                cute.arch.cp_async_commit_group()
            else:
                cute.copy(tiled_copy, tKgK, tKsK[None, None, None, pipe], pred=kv_pred)
                cute.arch.cp_async_commit_group()
                cute.copy(tiled_copy, tVgV, tVsV[None, None, None, pipe], pred=kv_pred)
                cute.arch.cp_async_commit_group()

        tVsV = thr_QKV.partition_D(sV)
        tVsV.fill(0.0)

        pipe = 0
        if kv_tiles_total > 1:
            copy_kv_tile(
                bidx,
                bidy,
                tiler,
                tile_start,
                pipe,
                tiles_per_block,
                mK_cache,
                mV_cache,
                sK,
                sV,
                block_table,
                thr_QKV,
                g2s_tiled_copy,
            )
        elif (
            kv_tiles_total == 1
        ):  # techincally should only apply to (bidz == num_bidz - 1)
            copy_kv_tile(
                bidx,
                bidy,
                tiler,
                tile_start,
                pipe,
                tiles_per_block,
                mK_cache,
                mV_cache,
                sK,
                sV,
                block_table,
                thr_QKV,
                g2s_tiled_copy,
                tKVpKV,
            )
        else:
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(1)  # leave gV -> sV pending
        cute.arch.sync_threads()
        cute.copy(s2r_tiled_copy_Q, tPsQ_copy, tPrQ_copy)

        exp_constant = LOG2_E * cute.math.rsqrt(cute.Float32(self.head_dim))
        norm = cute.make_rmem_tensor(
            (tPrP.shape[0][1], tPrP.shape[1]), dtype=cute.Float32
        )
        prev_max = cute.make_rmem_tensor(
            (tPrP.shape[0][1], tPrP.shape[1]), dtype=cute.Float32
        )
        curr_max = cute.make_rmem_tensor(
            (tPrP.shape[0][1], tPrP.shape[1]), dtype=cute.Float32
        )
        norm.fill(0.0)
        prev_max.fill(-cute.Float.inf)
        curr_max.fill(-cute.Float.inf)

        # mainloop
        for tile in range(tile_start, tile_end + 1):
            if tile + 1 < tile_end:  # normal--if next tile isn't last
                copy_kv_tile(
                    bidx,
                    bidy,
                    tiler,
                    tile + 1,
                    pipe ^ 1,
                    tiles_per_block,
                    mK_cache,
                    mV_cache,
                    sK,
                    sV,
                    block_table,
                    thr_QKV,
                    g2s_tiled_copy,
                )
            elif tile + 1 == tile_end:  # predicated
                copy_kv_tile(
                    bidx,
                    bidy,
                    tiler,
                    tile + 1,
                    pipe ^ 1,
                    tiles_per_block,
                    mK_cache,
                    mV_cache,
                    sK,
                    sV,
                    block_table,
                    thr_QKV,
                    g2s_tiled_copy,
                    tKVpKV,
                )
            else:
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_commit_group()

            tPrP.fill(0.0)
            cute.copy(s2r_tiled_copy_K, tPsK_copy[None, None, None, pipe], tPrK_copy)
            cute.gemm(tiled_mma, tPrP, tPrQ, tPrK, tPrP)

            if tile == tile_end:
                for mma_n in cutlass.range_constexpr(tPcP.shape[2]):
                    for frg_n in cutlass.range_constexpr(tPcP.shape[0][0]):
                        _, col = tPcP[(frg_n, 0), 0, mma_n]
                        token = tile * tiler[1] + col
                        if token >= cache_seqlen:
                            tPrP[(frg_n, None), None, mma_n].fill(-cute.Float.inf)

            prev_max.store(curr_max.load())
            for mma_m in cutlass.range_constexpr(tPrP.shape[1]):
                for frg_m in cutlass.range_constexpr(tPrP.shape[0][1]):
                    frg_max = (
                        tPrP[(None, frg_m), mma_m, None]
                        .load()
                        .reduce(
                            cute.ReductionOp.MAX,
                            prev_max[frg_m, mma_m],
                            reduction_profile=1,
                        )
                    )
                    curr_max[frg_m, mma_m] = cute.arch.warp_reduction(
                        val=frg_max, op=cute.math.max, threads_in_group=4
                    )
                    tPrP[(None, frg_m), mma_m, None] = cute.math.exp2(
                        (
                            tPrP[(None, frg_m), mma_m, None].load()
                            - curr_max[frg_m, mma_m]
                        )
                        * exp_constant
                    )
                    frg_sum = (
                        tPrP[(None, frg_m), mma_m, None]
                        .load()
                        .reduce(
                            cute.ReductionOp.ADD,
                            0.0,
                            reduction_profile=1,
                        )
                    )
                    norm[frg_m, mma_m] = (
                        cute.math.exp2(
                            (
                                (prev_max[frg_m, mma_m] - curr_max[frg_m, mma_m])
                                * exp_constant
                            )
                        )
                        * norm[frg_m, mma_m]
                        + frg_sum
                    )
                    # rescale accumulator before PV
                    tOrO[(None, frg_m), mma_m, None].store(
                        tOrO[(None, frg_m), mma_m, None].load()
                        * cute.math.exp2(
                            (
                                (prev_max[frg_m, mma_m] - curr_max[frg_m, mma_m])
                                * exp_constant
                            )
                        )
                    )

            tPrP_bf16 = cute.make_rmem_tensor_like(tPrP, dtype=cute.BFloat16)
            tPrP_bf16.store(tPrP.load().to(self.dtype))
            tOrP = cute.make_tensor(
                iterator=tPrP_bf16.iterator,
                layout=(
                    (tPrP.shape[0][0], tPrP.shape[0][1], 2),
                    tPrP.shape[1],
                    tPrP.shape[2] // 2,
                ),
            )  # does this view guarantee we're mapping the right modes?

            cute.arch.cp_async_wait_group(2)  # wait for gV -> sV
            cute.arch.sync_threads()
            cute.copy(s2r_tiled_copy_V, tOsV_copy[None, None, None, pipe], tOrV_copy)
            cute.gemm(tiled_mma, tOrO, tOrP, tOrV, tOrO)

            cute.arch.cp_async_wait_group(1)  # leave gV -> sV pending (next tile)
            cute.arch.sync_threads()
            pipe ^= 1

        for mma_m in cutlass.range_constexpr(tOrO.shape[1]):
            for frg_m in cutlass.range_constexpr(tOrO.shape[0][1]):
                norm[frg_m, mma_m] = cute.arch.warp_reduction(
                    val=norm[frg_m, mma_m], op=cute.math.add, threads_in_group=4
                )
                tOrO[(None, frg_m), mma_m, None].store(
                    tOrO[(None, frg_m), mma_m, None].load()
                    * (
                        cute.math.rcp(norm[frg_m, mma_m]) if kv_tiles_total > 0 else 0.0
                    )  # TODO: early exit instead
                )

        r2g_copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(),
            copy_internal_type=cute.Float32,
            num_bits_per_copy=64,
        )
        cute.copy(r2g_copy_atom, tOrO, tOgO, pred=tOpO)

        thr_lse = lse_tiled_copy.get_slice(tidx)
        tLSEgLSE = thr_lse.partition_D(g_lse_workspace)
        tLSEpLSE = cute.make_rmem_tensor(norm.shape[0], dtype=cute.Boolean)
        # not iterating over MMA_M here for brevity
        for i in cutlass.range_constexpr(tOcO.shape[0][1]):
            m, _ = tOcO[(0, i), 0, 0]
            tLSEpLSE[i] = m < self.group_size
        norm.store(
            (cute.math.log2(norm.load()) / LOG2_E)
            + (curr_max.load() * cute.math.rsqrt(cute.Float32(self.head_dim)))
        )  # reuse norm as LSE vector
        cute.copy(
            lse_tiled_copy,
            norm,
            tLSEgLSE,
            pred=tLSEpLSE,
        )

    @cute.kernel
    def reduce_kernel(
        self,
        out: cute.Tensor,
        workspace: cute.Tensor,
        lse_workspace: cute.Tensor,
        tiled_copy: cute.TiledCopy,
        lse_tiled_copy: cute.TiledCopy,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        gO = out[bidx, bidy, None, None]
        gW = workspace[bidx, bidy, None, None, None]
        gW = cute.make_tensor(
            gW.iterator,
            cute.make_layout(
                (gW.shape[1], gW.shape[2], gW.shape[0]),
                stride=(gW.stride[1], gW.stride[2], gW.stride[0]),
            ),
        )
        gLSE = lse_workspace[bidx, bidy, None, None]

        thr_copy = tiled_copy.get_slice(tidx)
        thr_lse_copy = lse_tiled_copy.get_slice(tidx)

        tWgW = thr_copy.partition_S(gW)
        tLSEgLSE = thr_lse_copy.partition_S(gLSE)
        tWrW = cute.make_rmem_tensor_like(tWgW)
        out = cute.make_rmem_tensor_like(tWrW[None, 0, 0, 0])
        tLSErLSE = cute.make_rmem_tensor_like(tLSEgLSE)
        rescaled_lse = cute.make_rmem_tensor_like(tLSErLSE)

        cute.copy(tiled_copy, tWgW, tWrW)
        cute.copy(lse_tiled_copy, tLSEgLSE, tLSErLSE)

        lse_max = tLSErLSE.load().reduce(
            cute.ReductionOp.MAX, -cute.Float32.inf, reduction_profile=1
        )
        rescaled_lse.store(cute.math.exp2((tLSErLSE.load() - lse_max) * LOG2_E))
        denom = rescaled_lse.load().reduce(
            cute.ReductionOp.ADD, 0.0, reduction_profile=1
        )
        out.store(
            (tWrW.load().reshape((4, 4)) * rescaled_lse.load().reshape((1, 4))).reduce(
                cute.ReductionOp.ADD, 0.0, reduction_profile=(None, 1)
            )
            * cute.math.rcp(denom)
        )
        out_conv = cute.make_rmem_tensor_like(out, dtype=self.dtype)
        out_conv.store(out.load().to(self.dtype))

        r2g_copy_atom = cute.make_copy_atom(
            op=cute.nvgpu.CopyR2GOp(),
            copy_internal_type=self.dtype,
            num_bits_per_copy=4 * self.dtype.width,
            load_cache_mode=cute.nvgpu.LoadCacheMode.STREAMING,
        )
        r2g_tiled_copy = cute.make_tiled_copy_tv(
            atom=r2g_copy_atom,
            thr_layout=cute.make_ordered_layout((8, 16), order=(1, 0)),
            val_layout=cute.make_ordered_layout((1, 4), order=(1, 0)),
        )
        r2g_thr_slice = r2g_tiled_copy.get_slice(tidx)
        tOrO = r2g_thr_slice.partition_D(gO)
        cute.copy(r2g_tiled_copy, cute.coalesce(out_conv), cute.coalesce(tOrO))