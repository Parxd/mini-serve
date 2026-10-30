"""Uses CUDA graph for each decode step to minimize remaining host overhead."""

import json
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
sd = load_file(hf_hub_download(MODEL_ID, "model.safetensors"), device="cpu")
cfg = json.load(open(hf_hub_download(MODEL_ID, "config.json")))


class EngineV3:
    def __init__(
        self,
        tokenizer: AutoTokenizer,
        cfg: dict,
        weights: dict[str, torch.Tensor],
        batch_size: int,
        device: str = "cuda",
    ):
        self.tokenizer = tokenizer
        self.tokenizer.pad_token = tokenizer.eos_token
        self.W = {k: v.to(device, torch.bfloat16) for k, v in weights.items()}
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.n_layers = cfg["num_hidden_layers"]
        self.head_dim = cfg["hidden_size"] // self.n_heads
        self.eps = cfg["rms_norm_eps"]
        self.max_context_size = cfg["max_position_embeddings"]
        self.batch_size = batch_size
        self.device = device
        self.k_cache = torch.empty(
            (self.n_layers, batch_size, self.max_context_size, self.n_kv, self.head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self.v_cache = torch.empty(
            (self.n_layers, batch_size, self.max_context_size, self.n_kv, self.head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self.graph = torch.cuda.CUDAGraph()

        # static placeholder tensors for CUDA graph
        # static across batches
        self.batch_idx = torch.arange(batch_size, device=device)
        self.mask_slots = torch.arange(self.max_context_size, device=device)
        # dynamic across batches, require copies
        self.seq_lens = torch.zeros(
            (batch_size), dtype=torch.long, device=device
        )  # input
        self.decode_ids = torch.zeros(
            (batch_size, 1), dtype=torch.long, device=device
        )  # input
        self.decode_logits = None  # output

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

    def _rope(self, x, cos, sin):
        x1, x2 = x.chunk(2, dim=-1)
        return x * cos + torch.cat([-x2, x1], dim=-1) * sin

    def _rms_norm(self, x, w):
        xf = x.float()
        return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(
            x.dtype
        )

    def _mlp(self, x, p):
        return (
            F.silu(x @ self.W[p + "gate_proj.weight"].T)
            * (x @ self.W[p + "up_proj.weight"].T)
        ) @ self.W[p + "down_proj.weight"].T

    def prefill(self, x: torch.Tensor, p: str, layer: int):
        _, S, _ = x.shape
        q = (x @ self.W[p + "q_proj.weight"].T).view(
            self.batch_size, S, self.n_heads, self.head_dim
        )
        print(self.W[p + "q_proj.weight"].shape)
        k = (x @ self.W[p + "k_proj.weight"].T).view(
            self.batch_size, S, self.n_kv, self.head_dim
        )  # [B, S, H, D]
        v = (x @ self.W[p + "v_proj.weight"].T).view(
            self.batch_size, S, self.n_kv, self.head_dim
        )

        q = self._rope(q, self.cos[:S, None, :], self.sin[:S, None, :])
        k = self._rope(k, self.cos[:S, None, :], self.sin[:S, None, :])
        self.k_cache[layer, :, :S, :, :] = k
        self.v_cache[layer, :, :S, :, :] = v

        o = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            enable_gqa=True,
        )
        return (
            o.transpose(1, 2).reshape(self.batch_size, S, -1)
            @ self.W[p + "o_proj.weight"].T
        )

    def decode(
        self,
        x: torch.Tensor,
        p: str,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
        layer: int,
    ):
        q = (x @ self.W[p + "q_proj.weight"].T).view(
            self.batch_size, 1, self.n_heads, self.head_dim
        )
        k = (x @ self.W[p + "k_proj.weight"].T).view(
            self.batch_size, 1, self.n_kv, self.head_dim
        )
        v = (x @ self.W[p + "v_proj.weight"].T).view(
            self.batch_size, 1, self.n_kv, self.head_dim
        )

        q = self._rope(q, cos, sin)
        k = self._rope(k, cos, sin)
        self.k_cache[layer, self.batch_idx, self.seq_lens, :, :] = k[:, 0, :, :]
        self.v_cache[layer, self.batch_idx, self.seq_lens, :, :] = v[:, 0, :, :]

        o = F.scaled_dot_product_attention( 
            q.transpose(1, 2),
            self.k_cache[layer, :, :, :, :].transpose(1, 2),
            self.v_cache[layer, :, :, :, :].transpose(1, 2),
            attn_mask=mask,
            is_causal=False,
            enable_gqa=True,
        )
        return (
            o.transpose(1, 2).reshape(self.batch_size, 1, -1)
            @ self.W[p + "o_proj.weight"].T
        )

    def forward(
        self,
        ids: torch.Tensor,
        is_prefill: bool = True,
    ):
        if is_prefill:
            x = self.W["model.embed_tokens.weight"][ids]
            
            for layer in range(self.n_layers):
                p = f"model.layers.{layer}."
                x = x + self.prefill(
                    self._rms_norm(x, self.W[p + "input_layernorm.weight"]),
                    p + "self_attn.",
                    layer,
                )
                x = x + self._mlp(
                    self._rms_norm(x, self.W[p + "post_attention_layernorm.weight"]),
                    p + "mlp.",
                )
            return (
                self._rms_norm(x, self.W["model.norm.weight"])
                @ self.W["lm_head.weight"].T
            )
        else:
            x = self.W["model.embed_tokens.weight"][ids]
            cos = self.cos[self.seq_lens, None, None, :]
            sin = self.sin[self.seq_lens, None, None, :]
            lens = self.seq_lens[:, None] + 1
            mask = (self.mask_slots[None, :] < lens)[
                :, None, None, :
            ]  # match [B, H, 1, S] shape of attn matrix

            for layer in range(self.n_layers):
                p = f"model.layers.{layer}."
                x = x + self.decode(
                    self._rms_norm(x, self.W[p + "input_layernorm.weight"]),
                    p + "self_attn.",
                    cos,
                    sin,
                    mask,
                    layer,
                )
                x = x + self._mlp(
                    self._rms_norm(x, self.W[p + "post_attention_layernorm.weight"]),
                    p + "mlp.",
                )
            return (
                self._rms_norm(x, self.W["model.norm.weight"])
                @ self.W["lm_head.weight"].T
            )

    @torch.inference_mode()
    def generate(
        self, prompts: list[list[dict[str, str]]], max_steps: int = 800
    ) -> list[str]:
        assert (
            len(prompts) == self.batch_size
        ), f"expected {self.batch_size} prompts, got {len(prompts)}"

        templated = [
            self.tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
        tokenized = self.tokenizer(templated, padding=True, return_tensors="pt")
        ids = tokenized.input_ids.to(self.device)
        mask = tokenized.attention_mask
        seq_lens = mask.sum(dim=-1).to(torch.long).to(self.device)
        self.seq_lens.copy_(seq_lens)

        if self.decode_logits is None:
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                for _ in range(3):
                    _ = self.forward(
                        self.decode_ids,
                        False,
                    )  # prefill later overwrites garbage written to KV-cache from this
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(self.graph):
                self.decode_logits = self.forward(
                    self.decode_ids,
                    False,
                )  # capture all input and output buffers

        out_tokens = []
        prefill_logits = self.forward(ids, is_prefill=True)
        next_id = prefill_logits[self.batch_idx, seq_lens - 1].argmax(-1, keepdim=True)
        out_tokens.append(next_id)
        self.decode_ids.copy_(next_id)

        eos_flags = next_id[:, 0] == self.tokenizer.eos_token_id
        for step in range(max_steps - 1):
            if eos_flags.all():
                break

            self.graph.replay()
            next_id = self.decode_logits[:, -1].argmax(-1, keepdim=True)
            self.seq_lens += 1
            out_tokens.append(next_id)
            self.decode_ids.copy_(next_id)

            eos_flags |= next_id[:, 0] == self.tokenizer.eos_token_id

        out = torch.concat(out_tokens, dim=1)
        texts = []
        for row in out.tolist():
            if self.tokenizer.eos_token_id in row:
                row = row[: row.index(self.tokenizer.eos_token_id)]
            texts.append(self.tokenizer.decode(row))
        return texts


if __name__ == "__main__":
    engine = EngineV3(tokenizer, cfg, sd, 2)
    batch1 = [
        [
            {
                "role": "user",
                "content": "How do you make a pizza?"
            }
        ],
        [
            {
                "role": "user",
                "content": "At what temperature does water boil in Celsius?",
            }
        ],
    ]
    batch2 = [
        [
            {
                "role": "user",
                "content": "How do you make concrete?"
            }
        ],
        [
            {
                "role": "user",
                "content": "where to visit on a vacation?",
            }
        ],
    ]
    res = engine.generate(batch1)
    for i in range(len(res)):
        print(batch1[i])
        print(f"\t{res[i]}\n")

    res = engine.generate(batch2)
    for i in range(len(res)):
        print(batch2[i])
        print(f"\t{res[i]}\n")
