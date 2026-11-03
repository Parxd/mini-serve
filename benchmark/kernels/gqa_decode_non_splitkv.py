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

torch.manual_seed(0)


def run(head_dim: int, tile_k: int, seq_len_min: int):
    batch = 4
    cache_seqlens = torch.randint(
        seq_len_min, MAX_LIMIT, (batch,), dtype=torch.int32, device="cuda"
    )  # exclusive
    cache_seqlens = torch.tensor([2, 2, 2, 2], dtype=torch.int32, device="cuda")  # debug
    print(cache_seqlens)

    assert cache_seqlens.max() <= MAX_LIMIT
    assert (
        len(cache_seqlens) == batch
    ), f"expected {batch} KV cache sizes, got {len(cache_seqlens)}"

    k_cache = torch.randn(
        batch, MAX_LIMIT, N_KV_HEADS, head_dim, dtype=DTYPE, device="cuda"
    )
    v_cache = torch.randn(
        batch, MAX_LIMIT, N_KV_HEADS, head_dim, dtype=DTYPE, device="cuda"
    )
    q = torch.randn(batch, 1, N_QUERY_HEADS, head_dim, dtype=DTYPE, device="cuda")
    k = torch.randn(batch, 1, N_KV_HEADS, head_dim, dtype=DTYPE, device="cuda")
    v = torch.randn(batch, 1, N_KV_HEADS, head_dim, dtype=DTYPE, device="cuda")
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
    compile_args = (
        cute.runtime.make_fake_compact_tensor(
            dtype=cute.BFloat16,
            shape=(
                batch,
                N_KV_HEADS,
                N_QUERY_HEADS // N_KV_HEADS,
                head_dim,
            ),
            stride_order=(3, 2, 1, 0),
            assumed_align=16,
        ),  # q
        cute.runtime.make_fake_compact_tensor(
            cute.BFloat16,
            (
                batch,
                MAX_LIMIT,
                N_KV_HEADS,
                head_dim,
            ),
            stride_order=(3, 2, 1, 0),
            assumed_align=16,
        ),  # k cache
        cute.runtime.make_fake_compact_tensor(
            cute.BFloat16,
            (
                batch,
                MAX_LIMIT,
                N_KV_HEADS,
                head_dim,
            ),
            stride_order=(3, 2, 1, 0),
            assumed_align=16,
        ),  # v cache
        cute.runtime.make_fake_compact_tensor(
            cute.BFloat16,
            (
                batch,
                1,
                N_KV_HEADS,
                head_dim,
            ),
            stride_order=(3, 2, 1, 0),
            assumed_align=16,
        ),  # k
        cute.runtime.make_fake_compact_tensor(
            cute.BFloat16,
            (
                batch,
                1,
                N_KV_HEADS,
                head_dim,
            ),
            stride_order=(3, 2, 1, 0),
            assumed_align=16,
        ),  # v
        cute.runtime.make_fake_compact_tensor(
            cute.BFloat16,
            (batch, N_KV_HEADS, N_QUERY_HEADS // N_KV_HEADS, head_dim),
            stride_order=(3, 2, 1, 0),
            assumed_align=16,
        ),  # o
        cute.runtime.make_fake_compact_tensor(cute.Int32, (batch,)),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
    )
    compiled = cute.compile(
        GQADecodeNonSplitKV(config),
        *compile_args,
        # options="remarks{ptx} --enable-tvm-ffi",
        options="--enable-tvm-ffi",
    )
    compiled(q_packed, k_cache, v_cache, k, v, o_packed, cache_seqlens)

    o_flash_attn = flash_attn_with_kvcache(
        q, k_cache, v_cache, k, v, cache_seqlens=cache_seqlens, num_splits=1
    )
    torch.testing.assert_close(o.float(), o_flash_attn.float(), atol=2e-2, rtol=2e-2)
    print(f"head_dim={head_dim}, tile_k={tile_k}: passed")

    kernel_res = benchmark(
        lambda: compiled(q_packed, k_cache, v_cache, k, v, o_packed, cache_seqlens),
        name="gqa-decode",
    )
    flash_attn_bench = benchmark(
        lambda: flash_attn_with_kvcache(
            q, k_cache, v_cache, k, v, cache_seqlens=cache_seqlens, num_splits=1
        ),
        name="flash-attn",
    )
    print(kernel_res)
    print(flash_attn_bench)
    print("\n")


if __name__ == "__main__":
    cache_seqlen_min = 50  # cache_seqlens on [cache_seqlen_min, MAX_LIMIT) interval
    tests = ((64, 128),)
    for head_dim, tile_k in tests:
        run(head_dim, tile_k, cache_seqlen_min)
