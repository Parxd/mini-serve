"""PagedAttention."""

from collections import deque
from dataclasses import dataclass, field
import json
from typing import List
import uuid

import torch
import torch.nn.functional as F

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer



MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
sd = load_file(hf_hub_download(MODEL_ID, "model.safetensors"), device="cpu")
cfg = json.load(open(hf_hub_download(MODEL_ID, "config.json")))


class EngineV5:
    def __init__(
        self,
        tokenizer: AutoTokenizer,
        cfg: dict,
        weights: dict[str, torch.Tensor],
        device: str = "cuda",
        max_memory: float = 0.9,
        max_batch_size: int = 4,
    ):
        self.tokenizer = tokenizer
        self.tokenizer.pad_token = tokenizer.eos_token
        self.W = {k: v.to(device, torch.bfloat16) for k, v in weights.items()}
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.n_layers = cfg["num_hidden_layers"]
        self.head_dim = cfg["hidden_size"] // self.n_heads
        self.eps = cfg["rms_norm_eps"]
        self.max_batch_size = max_batch_size
        self.max_context_size = cfg["max_position_embeddings"]
        self.device = device

        inv_freq = 1.0 / (
            cfg.get("rope_theta", 10000.0)
            ** (
                torch.arange(0, self.head_dim, 2, device=device).float() / self.head_dim
            )
        )
        pos = torch.arange(self.max_context_size, device=device).float()
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos = emb.cos().to(torch.bfloat16)
        self.sin = emb.sin().to(torch.bfloat16)

        dtype_size = 2  # 16-bit dtypes
        tokens_per_block = 128
        cache_block_size = tokens_per_block * self.n_kv * self.head_dim * dtype_size
        cache_memory = self._alloc_device_memory(max_memory)

        self.cache_num_blocks = int(cache_memory // self.n_layers // 2 // cache_block_size)
        self.k_cache = torch.empty(
            (
                self.n_layers,
                self.cache_num_blocks,
                tokens_per_block,
                self.n_kv,
                self.head_dim,
            ),
            dtype=torch.bfloat16,
            device=device,
        )
        self.v_cache = torch.empty(
            (
                self.n_layers,
                self.cache_num_blocks,
                tokens_per_block,
                self.n_kv,
                self.head_dim,
            ),
            dtype=torch.bfloat16,
            device=device,
        )

    def _rms_norm(self, x, w):
        xf = x.float()
        return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(
            x.dtype
        )

    def _rope(self, x, cos, sin):
        x1, x2 = torch.chunk(x, 2, dim=-1)  # (i, d/2 + i) pairs
        return x * cos + (torch.cat((-x2, x1), dim=-1) * sin)

    def _mlp(self, x, p):
        return (
            F.silu(x @ self.W[p + "gate_proj.weight"].T)
            * (x @ self.W[p + "up_proj.weight"].T)
        ) @ self.W[p + "down_proj.weight"].T

    def _dummy_fwd(self):
        dummy_ids = torch.zeros(
            (self.max_batch_size, self.max_context_size),
            dtype=torch.int,
            device=self.device,
        )
        x = self.W["model.embed_tokens.weight"][dummy_ids]
        for layer in range(self.n_layers):
            p = f"model.layers.{layer}."

            # attn.
            pre_attn_norm = self._rms_norm(x, self.W[p + "input_layernorm.weight"])
            q_proj = (pre_attn_norm @ self.W[p + "self_attn.q_proj.weight"].T).view(
                self.max_batch_size, self.max_context_size, self.n_heads, self.head_dim
            )
            k_proj = (pre_attn_norm @ self.W[p + "self_attn.k_proj.weight"].T).view(
                self.max_batch_size, self.max_context_size, self.n_kv, self.head_dim
            )
            v_proj = (pre_attn_norm @ self.W[p + "self_attn.v_proj.weight"].T).view(
                self.max_batch_size, self.max_context_size, self.n_kv, self.head_dim
            )
            q_rope = self._rope(q_proj, self.cos[:, None, :], self.sin[:, None, :])
            k_rope = self._rope(k_proj, self.cos[:, None, :], self.sin[:, None, :])
            o = F.scaled_dot_product_attention(
                q_rope.transpose(1, 2),
                k_rope.transpose(1, 2),
                v_proj.transpose(1, 2),
                enable_gqa=True,
            ).transpose(1, 2)
            o_proj = o.flatten(start_dim=2) @ self.W[p + "self_attn.o_proj.weight"].T
            x = x + o_proj

            # mlp
            post_attn_norm = self._rms_norm(
                x, self.W[p + "post_attention_layernorm.weight"]
            )
            mlp = self._mlp(post_attn_norm, p + "mlp.")
            x = x + mlp

        model_norm = self._rms_norm(x, self.W["model.norm.weight"])
        lm_out = (
            self._rms_norm(x, self.W["model.norm.weight"]) @ self.W["lm_head.weight"].T
        )

    def _alloc_device_memory(self, memory_allowed: float) -> int:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        self._dummy_fwd()

        free, total = torch.cuda.mem_get_info()
        used = total - free  # for ctx, weights, activations, etc.
        return total * memory_allowed - used


@dataclass
class Request:
    id: uuid.uuid4
    input_tokens: list[int]
    output_tokens: list[int]
    is_complete: bool


class PagedKVCache:
    def __init__(
        self, num_blocks, block_size, batch_size
    ):
        self.max_batch_size = batch_size
        self.num_blocks = num_blocks
        self.block_size = block_size  # toks per block
        self.block_table = [[] for _ in range(batch_size)]
        self.free_blocks = set([i for i in range(self.num_blocks)])
        self.seq_lens = []

    def allocate(self, sequence_id: int, num_tokens: int = 1):
        if sequence_id < 0 or sequence_id >= self.max_batch_size:
            raise RuntimeError(
                f"Sequence index {sequence_id} exceeds batch size={self.max_batch_size}."
            )

        if not len(self.free_blocks):
            # preempt a lower-prio sequence in continuous batching
            # can precompute we have available memory in static batching to avoid this
            pass
        num_blocks = -(-num_tokens // self.block_size)
        for _ in range(num_blocks):
            block = self.free_blocks.pop()
            self.block_table[sequence_id].append(block)

    def free(self, sequence_id: int):
        # assumes ALL of a sequence's blocks are wiped on completion!
        for block in self.block_table[sequence_id]:
            self.free_blocks.add(block)
        self.block_table[sequence_id] = []


class Scheduler:
    def __init__(self, max_batch_size: int):
        self.max_batch_size = max_batch_size
        self.queue = deque()
        self.batch: List[Request] = []

    def _fill_batch(self):
        while self.queue and len(self.batch) < self.max_batch_size:
            self.batch.append(self.queue.popleft())

    def step(self):
        self._fill_batch()
        # engine forward logic...

        # check EoS for each request (if EoS token emitted or reached max_context_size)
        is_eos = []  # list of booleans, length=len(self.batch)

    def add_request(self, request: Request):
        self.queue.append(request)


engine = EngineV5(
    tokenizer=tokenizer,
    cfg=cfg,
    weights=sd,
    device="cuda",
    max_memory=0.95,
    max_batch_size=4,
)
scheduler = Scheduler(max_batch_size=4)
req1 = Request(uuid.uuid4(), [0], [], False)
req2 = Request(uuid.uuid4(), [0], [], False)
req3 = Request(uuid.uuid4(), [0], [], False)

scheduler.add_request(req1)
scheduler.add_request(req2)
scheduler.add_request(req3)
scheduler.step()
