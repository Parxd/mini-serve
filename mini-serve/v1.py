"""Most naive implementation. Static batching, no KV-caching."""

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

W = {k: v.to(device, torch.bfloat16) for k, v in sd.items()}
n_heads = cfg["num_attention_heads"]
n_kv = cfg["num_key_value_heads"]
n_layers = cfg["num_hidden_layers"]
head_dim = cfg["hidden_size"] // n_heads
eps = cfg["rms_norm_eps"]
context_size = cfg["max_position_embeddings"]
inv_freq = 1.0 / (
    cfg.get("rope_theta", 10000.0)
    ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
)
batch_size = 1


def rms_norm(x, w):
    xf = x.float()
    return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def rope(x, cos, sin):  # x: [B, H, T, D]
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


def attention(x, p, cos, sin):
    B, T, _ = x.shape
    q = (x @ W[p + "q_proj.weight"].T).view(B, T, n_heads, head_dim).transpose(1, 2)
    k = (x @ W[p + "k_proj.weight"].T).view(B, T, n_kv, head_dim).transpose(1, 2)
    v = (x @ W[p + "v_proj.weight"].T).view(B, T, n_kv, head_dim).transpose(1, 2)
    q, k = rope(q, cos, sin), rope(k, cos, sin)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    return o.transpose(1, 2).reshape(B, T, -1) @ W[p + "o_proj.weight"].T


def mlp(x, p):
    return (
        F.silu(x @ W[p + "gate_proj.weight"].T) * (x @ W[p + "up_proj.weight"].T)
    ) @ W[p + "down_proj.weight"].T


def forward(ids):  # ids: [B, T] -> logits [B, T, vocab]
    pos = torch.arange(ids.shape[1], device=device).float()
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos, sin = emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)

    x = W["model.embed_tokens.weight"][ids]
    for i in range(n_layers):
        p = f"model.layers.{i}."
        x = x + attention(
            rms_norm(x, W[p + "input_layernorm.weight"]), p + "self_attn.", cos, sin
        )
        x = x + mlp(rms_norm(x, W[p + "post_attention_layernorm.weight"]), p + "mlp.")
    return rms_norm(x, W["model.norm.weight"]) @ W["lm_head.weight"].T


@torch.inference_mode()
def generate(prompt, max_new_tokens=64):
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    prompt_len = ids.shape[1]
    for _ in range(
        max_new_tokens
    ):  # greedy, no KV cache: recompute the full sequence each step
        next_id = forward(ids)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=-1)
        if next_id.item() == tokenizer.eos_token_id:
            break
    return [tokenizer.decode(row[prompt_len:], skip_special_tokens=True) for row in ids]


if __name__ == "__main__":
    prompts = ["How do you code?"]
    assert batch_size == 1
    assert len(prompts) == batch_size
    gen = generate(prompts)

    print(prompts[0] + gen[0])
    print("\n")
