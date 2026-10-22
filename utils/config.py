from dataclasses import dataclass
from typing import Optional
import torch
from cutlass import cute


@dataclass(frozen=True)
class GQADecodeConfig:
    group_size: int
    tile_q: int    # MMA-M
    tile_k: int    # MMA-N
    head_dim: int  # MMA-K
    num_stages: int
    num_warps: int
    dtype: cute.Numeric = cute.BFloat16
