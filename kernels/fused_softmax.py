import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream  # CUstream

LOG2_E = 1.44269504089


class FusedSoftmax:
    def __init__(self, num_warps: int, dtype: cute.Numeric):
        assert num_warps in (2, 4, 8)
        assert dtype in (cute.Float16, cute.BFloat16, cute.Float32)
        self.num_warps = num_warps
        self.dtype = dtype

    @cute.jit
    def __call__(
        self, in_tensor: cute.Tensor, out_tensor: cute.Tensor, stream: CUstream, use_heuristic=True
    ):
        M, N = in_tensor.shape
        num_threads = self.num_warps * 32

        in_copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            self.dtype,
            num_bits_per_copy=128,  # TODO: enforce divisibility conditions
            load_cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL,  # TODO: make sure this is right
        )
        in_tiled_copy = cute.make_tiled_copy_tv(
            atom=in_copy_atom,
            thr_layout=cute.make_layout((num_threads,)),
            val_layout=cute.make_layout((128 // self.dtype.width)),
        )
        out_copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(),
            self.dtype,
            num_bits_per_copy=128,
            # load_cache_mode=cute.nvgpu.LoadCacheMode.STREAMING,
        )
        out_tiled_copy = cute.make_tiled_copy_tv(
            atom=out_copy_atom,
            thr_layout=cute.make_layout((num_threads,)),
            val_layout=cute.make_layout((128 // self.dtype.width)),
        )
        self._kernel(in_tensor, out_tensor, in_tiled_copy, out_tiled_copy).launch(
            grid=(M, 1, 1), block=(num_threads, 1, 1), stream=stream
        )

    @cute.kernel
    def _kernel(
        self,
        mX: cute.Tensor,
        mY: cute.Tensor,
        in_tiled_copy: cute.TiledCopy,
        out_tiled_copy: cute.TiledCopy,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        smem_alloc = cutlass.memory.SmemAllocator()
        smem_workspace = smem_alloc.allocate_tensor(
            element_type=cute.Float32,
            layout=cute.make_layout(
                (
                    2,
                    self.num_warps,
                ),
                stride=(self.num_warps, 1),
            ),
            byte_alignment=self.num_warps * (self.dtype.width // 8),
        )
        tXrX_smem = cute.make_rmem_tensor_like(smem_workspace[0, None])
        s2r_atom = cute.make_copy_atom(
            cute.nvgpu.CopyS2ROp(),
            self.dtype,
            num_bits_per_copy=self.num_warps * cute.Float32.width,
        )

        gX = mX[bidx, None]
        gY = mY[bidx, None]
        cX = cute.make_identity_tensor(gX.shape)

        in_thr_copy = in_tiled_copy.get_slice(tidx)
        out_thr_copy = out_tiled_copy.get_slice(tidx)
        tXgX = in_thr_copy.partition_S(gX)
        tXcX = in_thr_copy.partition_S(cX)
        tYgY = out_thr_copy.partition_D(gY)
        tXrX_in = cute.make_rmem_tensor_like(tXgX)
        tXrX = cute.make_rmem_tensor(tXrX_in.layout, dtype=cute.Float32)
        tXrX.fill(-self.dtype.inf)

        num_copies = tXgX.shape[1][0]
        tXpX = cute.make_rmem_tensor((1, num_copies), dtype=cute.Boolean)
        for i in cutlass.range_constexpr(num_copies):
            (col,) = tXcX[0, i]
            tXpX[0, i] = col < gX.shape[0]

        cute.copy(in_tiled_copy, tXgX, tXrX_in, pred=tXpX)
        tXrX.store(tXrX_in.load().to(cute.Float32))

        thr_max = tXrX.load().reduce(
            op=cute.ReductionOp.MAX, init_val=-self.dtype.inf, reduction_profile=1
        )
        warp_max = cute.arch.warp_reduction(val=thr_max, op=cute.math.max)
        if tidx % 32 == 0:
            # cute.copy(cute.nvgpu.CopyR2SOp(), smem_workspace[tidx // 32], warp_max)
            smem_workspace[0, tidx // 32] = warp_max
        cute.arch.sync_threads()
        cute.copy(
            s2r_atom,
            smem_workspace[0, None],
            tXrX_smem,
        )
        row_max = tXrX_smem.load().reduce(
            op=cute.ReductionOp.MAX, init_val=-self.dtype.inf, reduction_profile=1
        )

        tXrX.store(cute.math.exp2((tXrX.load() - row_max) * self.dtype(LOG2_E)))
        thr_sum = tXrX.load().reduce(
            op=cute.ReductionOp.ADD, init_val=0.0, reduction_profile=1
        )
        warp_sum = cute.arch.warp_reduction(val=thr_sum, op=cute.math.add)

        if tidx % 32 == 0:
            smem_workspace[1, tidx // 32] = warp_sum
        cute.arch.sync_threads()
        cute.copy(
            s2r_atom,
            smem_workspace[1, None],
            tXrX_smem,
        )
        row_sum = tXrX_smem.load().reduce(
            op=cute.ReductionOp.ADD, init_val=0.0, reduction_profile=1
        )

        tXrX.store(tXrX.load() * cute.rcp(row_sum))
        tXrX_in.store(tXrX.load().to(self.dtype))
        cute.copy(out_tiled_copy, tXrX_in, tYgY)  # TODO: add predication
