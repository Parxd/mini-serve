"""Decode GQA kernel with 2-stage pipelining."""

import math

import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from flash_attn import flash_attn_with_kvcache

from utils.bench import benchmark
from utils.config import GQADecodeConfig

LOG2_E = 1.44269504089
torch.manual_seed(0)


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
        assert config.head_dim in (128, 192, 256)
        assert config.num_stages in (2,)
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
        k: cute.Tensor,
        v: cute.Tensor,
        o: cute.Tensor,
        kv_seq_lens: cute.Tensor,
    ):
        mma_inst = (16, 8, 16)
        mma_tile = (self.num_warps, 1, 1)
        num_threads = self.num_warps * 32

        g2s_copy_atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(), self.dtype, num_bits_per_copy=128
        )
        g2s_thr_per_row = math.gcd(self.head_dim // 8, num_threads)
        g2s_tiled_copy_thr = cute.make_ordered_layout(
            (num_threads // g2s_thr_per_row, g2s_thr_per_row), (1, 0)
        )
        g2s_tiled_copy = cute.make_tiled_copy_tv(
            g2s_copy_atom,
            g2s_tiled_copy_thr,
            cute.make_ordered_layout((1, 8), (1, 0)),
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
            q.shape[0],
            k.shape[2],
            1,
        )
        block_dims = (num_threads, 1, 1)
        self.kernel(
            q,
            k,
            v,
            o,
            kv_seq_lens,
            sQ,
            sKV,
            g2s_tiled_copy,
            g2s_tiled_copy,
            tiled_mma,
        ).launch(
            grid=grid_dims,
            block=block_dims,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        kv_seq_lens: cute.Tensor,
        sQ_layout: cute.ComposedLayout,
        sKV_layout: cute.ComposedLayout,
        tiled_copy_Q: cute.TiledCopy,
        tiled_copy_KV: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        tiler = (self.tile_q, self.tile_k, self.head_dim)
        coord = (0, None, 0)

        gQ = cute.local_tile(
            mQ[bidx, bidy, None, None], tiler=tiler, coord=coord, proj=(1, None, 1)
        )
        gK = cute.local_tile(
            mK[bidx, None, bidy, None], tiler=tiler, coord=coord, proj=(None, 1, 1)
        )
        gV = cute.local_tile(
            mV[bidx, None, bidy, None], tiler=tiler, coord=coord, proj=(None, 1, 1)
        )
        gO = cute.local_tile(
            mO[bidx, bidy, None, None], tiler=tiler, coord=coord, proj=(1, None, 1)
        )
        kv_seq_len = kv_seq_lens[bidx]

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

        print(f"\tgQ: {gQ}")
        print(f"\tgK: {gK}")
        print(f"\tgV: {gV}")
        print(f"\tgO: {gO}\n")
        print(f"\tsQ: {sQ}")
        print(f"\tsK: {sK}")
        print(f"\tsV: {sV}")
        print(f"\tsVt: {sVt}\n")

        # G2S copy slices
        tQ = tiled_copy_Q.get_slice(tidx)
        tK = tV = tiled_copy_KV.get_slice(tidx)
        cQ = cute.make_identity_tensor((tiler[0], tiler[2]))
        m_cKV = cute.make_identity_tensor(mK[bidx, None, bidy, None].shape)
        g_cKV = cute.local_tile(m_cKV, tiler=tiler, coord=coord, proj=(None, 1, 1))
        tQgQ = tQ.partition_S(gQ)
        tQcQ = tQ.partition_S(cQ)
        tKgK = tK.partition_S(gK)
        tKVcKV = tK.partition_S(g_cKV)
        tVgV = tV.partition_S(gV)
        tQsQ = tQ.partition_D(sQ)
        tKsK = tK.partition_D(sK)
        tVsV = tV.partition_D(sV)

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
        tOcV = thr_mma.partition_B(cV)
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

        # G2S copy predications
        kv_tile_idx = 0
        kv_tiles_total = cute.ceil_div(kv_seq_len, tiler[1])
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
                tKVcKV_pred[0, (i, j)] = m < kv_seq_len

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
                    if col + j * self.tile_k >= kv_seq_len:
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
            # if remaining == 0:
            #     for m in cutlass.range_constexpr(cute.size(tOcV, mode=[0])):
            #         for n in cutlass.range_constexpr(tOcV.shape[2]):
            #             _, kv = tOcV[m, 0, n]  # convert to global coord space again
            #             if kv + j * self.tile_k >= kv_seq_len:
            #                 tOrV[m, None, n].fill(0.0)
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


# constexprs
N_QUERY_HEADS = 64
N_KV_HEADS = 8
MAX_LIMIT = 2048
DTYPE = torch.bfloat16


def sdpa_ref(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_seq_lens: torch.Tensor,
):
    outputs = []
    for batch_idx, seqlen_k in enumerate(kv_seq_lens.tolist()):
        qq = q[batch_idx : batch_idx + 1].float().permute(0, 2, 1, 3)
        kk = k_cache[batch_idx : batch_idx + 1, :seqlen_k].float().permute(0, 2, 1, 3)
        vv = v_cache[batch_idx : batch_idx + 1, :seqlen_k].float().permute(0, 2, 1, 3)
        outputs.append(
            torch.nn.functional.scaled_dot_product_attention(
                qq, kk, vv, is_causal=False, enable_gqa=True
            )
        )
    out = torch.cat(outputs, dim=0)
    return out.permute(0, 2, 1, 3)


def run(head_dim: int, tile_k: int):
    batch = 4
    kv_seq_lens = torch.tensor(
        [64, 65, 120, 250], dtype=torch.int32, device="cuda"
    )  # exclusive, per-batch
    assert kv_seq_lens.max() <= MAX_LIMIT
    assert (
        len(kv_seq_lens) == batch
    ), f"expected {batch} KV cache sizes, got {len(kv_seq_lens)}"

    # simulate unpaged KV-caches
    k_cache = torch.randn(
        batch, MAX_LIMIT, N_KV_HEADS, head_dim, dtype=DTYPE, device="cuda"
    )
    v_cache = torch.randn(
        batch, MAX_LIMIT, N_KV_HEADS, head_dim, dtype=DTYPE, device="cuda"
    )
    q = torch.randn(batch, 1, N_QUERY_HEADS, head_dim, dtype=DTYPE, device="cuda")
    o = torch.empty(batch, 1, N_QUERY_HEADS, head_dim, dtype=DTYPE, device="cuda")
    # pack query heads that share a KV head
    q_packed = q.view(batch, N_KV_HEADS, N_QUERY_HEADS // N_KV_HEADS, head_dim)
    o_packed = o.view(batch, N_KV_HEADS, N_QUERY_HEADS // N_KV_HEADS, head_dim)
    config = GQADecodeConfig(
        group_size=N_QUERY_HEADS // N_KV_HEADS,
        tile_q=64,
        tile_k=tile_k,
        head_dim=head_dim,
        num_stages=2,
        num_warps=4,
    )
    args = (
        from_dlpack(q_packed, assumed_align=16).mark_compact_shape_dynamic(mode=0),
        from_dlpack(k_cache, assumed_align=16).mark_compact_shape_dynamic(mode=0),
        from_dlpack(v_cache, assumed_align=16).mark_compact_shape_dynamic(mode=0),
        from_dlpack(o_packed, assumed_align=16).mark_compact_shape_dynamic(mode=0),
        from_dlpack(kv_seq_lens).mark_layout_dynamic(),
    )
    compiled = cute.compile(
        GQADecodeNonSplitKV(config),
        *args,
        options="remarks{ptx}",
    )
    compiled(*args)

    # o_sdpa = sdpa_ref(q, k_cache, v_cache, kv_seq_lens)
    o_flash_attn = flash_attn_with_kvcache(
        q, k_cache, v_cache, cache_seqlens=kv_seq_lens, num_splits=1
    )
    # torch.testing.assert_close(o.float(), o_sdpa.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(o.float(), o_flash_attn.float(), atol=2e-2, rtol=2e-2)
    print(f"head_dim={head_dim}, tile_k={tile_k}: passed")

    kernel_res = benchmark(
        lambda: compiled(*args),
        name="gqa-decode",
    )
    flash_attn_bench = benchmark(
        lambda: flash_attn_with_kvcache(
            q, k_cache, v_cache, cache_seqlens=kv_seq_lens, num_splits=1
        ),
        name="flash-attn"
    )
    print(kernel_res)
    print(flash_attn_bench)


def main():
    tests = (
        (128, 64),
        (192, 32),
        (256, 32)
    )
    for head_dim, tile_k in tests:
        run(head_dim, tile_k)


if __name__ == "__main__":
    main()
