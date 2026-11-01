import torch
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from kernels.gqa_decode_non_splitkv import GQADecodeNonSplitKV
from flash_attn import flash_attn_with_kvcache
from utils.config import GQADecodeConfig
from utils.bench import benchmark

N_QUERY_HEADS = 64
N_KV_HEADS = 8
MAX_LIMIT = 2048
DTYPE = torch.bfloat16


def run(head_dim: int, tile_k: int):
    batch = 4
    kv_seq_lens = torch.tensor(
        [1000, 2000, 1200, 1060], dtype=torch.int32, device="cuda"
    )  # exclusive
    assert kv_seq_lens.max() <= MAX_LIMIT
    assert (
        len(kv_seq_lens) == batch
    ), f"expected {batch} KV cache sizes, got {len(kv_seq_lens)}"

    k_cache = torch.randn(
        batch, MAX_LIMIT, N_KV_HEADS, head_dim, dtype=DTYPE, device="cuda"
    )
    v_cache = torch.randn(
        batch, MAX_LIMIT, N_KV_HEADS, head_dim, dtype=DTYPE, device="cuda"
    )
    q = torch.randn(batch, 1, N_QUERY_HEADS, head_dim, dtype=DTYPE, device="cuda")
    o = torch.empty(batch, 1, N_QUERY_HEADS, head_dim, dtype=DTYPE, device="cuda")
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
        # options="remarks{ptx}",
    )
    compiled(*args)

    o_flash_attn = flash_attn_with_kvcache(
        q, k_cache, v_cache, cache_seqlens=kv_seq_lens, num_splits=1
    )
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
        name="flash-attn",
    )
    print(kernel_res)
    print(flash_attn_bench)
    print("\n")


if __name__ == "__main__":
    tests = ((64, 128), (128, 64), (192, 32), (256, 16))
    for head_dim, tile_k in tests:
        run(head_dim, tile_k)
