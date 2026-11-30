import torch
import torch.nn.functional as F
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings.driver import CUstream

from kernels.fused_softmax import FusedSoftmax
from utils.bench import benchmark

torch.manual_seed(0)    

SHAPES = [
    (1, 128),
    (16, 512),
    (128, 128),
    (256, 256),
    (128, 1024),
    (1024, 1024),
    (512, 2048),
    (256, 4096),
    (128, 8192),
    (4096, 128),
]

def current_cu_stream():
    return CUstream(torch.cuda.current_stream().cuda_stream)

dtype, cute_dtype = torch.float16, cute.Float16
M, N = 1024, 2048
spread_factor = 2
logits = torch.randn((M, N), dtype=dtype, device="cuda") * spread_factor
torch_ref = F.softmax(logits, dim=1)

res = torch.empty((M, N), dtype=dtype, device="cuda")
kernel = cute.compile(
    FusedSoftmax(num_warps=4, dtype=cute_dtype),
    from_dlpack(logits, assumed_align=16),
    from_dlpack(res, assumed_align=16),
    current_cu_stream(),
)
kernel(logits, res, current_cu_stream())
torch.testing.assert_close(res, torch_ref)

# benchmarking
torch_fn = lambda: F.softmax(logits, dim=1)
torch_fn()
torch.cuda.synchronize()
g1 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g1):
    torch_fn()
torch_bench = benchmark(g1.replay, name="torch-ref")
print(torch_bench)

kernel_fn = lambda: kernel(logits, res, current_cu_stream())
kernel_fn()
torch.cuda.synchronize()
g2 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g2):
    kernel_fn()
kernel_bench = benchmark(g2.replay, name="kernel")
print(kernel_bench)
