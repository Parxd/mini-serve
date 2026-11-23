import torch
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from kernels.gqa_decode_splitkv_paged import GQADecodeSplitKVPaged
from flash_attn import flash_attn_with_kvcache
from utils.config import GQADecodeConfig
from utils.bench import benchmark

N_QUERY_HEADS = 64
N_KV_HEADS = 8
MAX_LIMIT = 2048
NUM_BLOCKS = 512
BLOCK_SIZE = 256
NUM_SPLITS = 4
DTYPE = torch.bfloat16

torch.manual_seed(0)


def run(head_dim: int, tile_k: int, seq_len_min: int):
    tile_q = 64
    batch_size = 4
    cache_seqlens = torch.randint(
        seq_len_min, MAX_LIMIT, (batch_size,), dtype=torch.int32, device="cuda"
    )  # exclusive

    assert cache_seqlens.max() <= MAX_LIMIT
    assert (
        len(cache_seqlens) == batch_size
    ), f"expected {batch_size} KV cache sizes, got {len(cache_seqlens)}"

    max_num_blocks = -(-cache_seqlens.max() // BLOCK_SIZE)
    assert NUM_BLOCKS > batch_size * max_num_blocks, "increase NUM_BLOCKS for test"
    block_table = torch.randperm(batch_size * max_num_blocks, device="cuda").reshape(
        (batch_size, max_num_blocks)
    )
    k_cache1 = torch.randn(
        NUM_BLOCKS, BLOCK_SIZE, N_KV_HEADS, head_dim, dtype=DTYPE, device="cuda"
    )
    v_cache1 = torch.randn(
        NUM_BLOCKS, BLOCK_SIZE, N_KV_HEADS, head_dim, dtype=DTYPE, device="cuda"
    )
    k_cache2 = k_cache1.clone()
    v_cache2 = v_cache1.clone()
    q = torch.randn(batch_size, 1, N_QUERY_HEADS, head_dim, dtype=DTYPE, device="cuda")
    k = torch.randn(batch_size, 1, N_KV_HEADS, head_dim, dtype=DTYPE, device="cuda")
    v = torch.randn(batch_size, 1, N_KV_HEADS, head_dim, dtype=DTYPE, device="cuda")
    o = torch.empty(batch_size, 1, N_QUERY_HEADS, head_dim, dtype=DTYPE, device="cuda")
    q_packed = q.view(batch_size, N_KV_HEADS, N_QUERY_HEADS // N_KV_HEADS, head_dim)
    o_packed = o.view(batch_size, N_KV_HEADS, N_QUERY_HEADS // N_KV_HEADS, head_dim)
    workspace = torch.zeros(
        (batch_size, N_KV_HEADS, NUM_SPLITS, N_QUERY_HEADS // N_KV_HEADS, head_dim),
        dtype=torch.float32,
        device="cuda",
    )
    lse_workspace = torch.empty(
        (batch_size, N_KV_HEADS, NUM_SPLITS, N_QUERY_HEADS // N_KV_HEADS),
        dtype=torch.float32,
        device="cuda",
    )
    config = GQADecodeConfig(
        group_size=N_QUERY_HEADS // N_KV_HEADS,
        tile_q=tile_q,
        tile_k=tile_k,
        head_dim=head_dim,
        num_stages=2,
        num_warps=4,
        num_splits=NUM_SPLITS,
    )
    args = (
        from_dlpack(q_packed, assumed_align=16),
        from_dlpack(k_cache1, assumed_align=16),
        from_dlpack(v_cache1, assumed_align=16),
        from_dlpack(k, assumed_align=16),
        from_dlpack(v, assumed_align=16),
        from_dlpack(o_packed, assumed_align=16),
        from_dlpack(block_table, assumed_align=16),
        from_dlpack(cache_seqlens, assumed_align=16),
        from_dlpack(workspace, assumed_align=16),
        from_dlpack(lse_workspace, assumed_align=16),
    )
    kernel = cute.compile(GQADecodeSplitKVPaged(config), *args)
    kernel(*args)

    o_flash_attn = flash_attn_with_kvcache(
        q=q, k_cache=k_cache2, v_cache=v_cache2, cache_seqlens=cache_seqlens, block_table=block_table.to(torch.int32)
    )
    torch.testing.assert_close(o.float(), o_flash_attn.float(), atol=2e-2, rtol=2e-2)
    print(f"head_dim={head_dim}, tile_k={tile_k}: passed")

    kernel_res = benchmark(
        lambda: kernel(*args),
        name="gqa-decode",
    )
    flash_attn_bench = benchmark(
        lambda: flash_attn_with_kvcache(
            q=q, k_cache=k_cache2, v_cache=v_cache2, cache_seqlens=cache_seqlens, block_table=block_table.to(torch.int32)
        ),
        name="flash-attn",
    )
    print(kernel_res)
    print(flash_attn_bench)
    print("\n")


if __name__ == "__main__":
    run(head_dim=64, tile_k=128, seq_len_min=100)
