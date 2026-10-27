"""Adds naive contiguous KV-caching. Uses static batching."""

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

batch_size = 2
k_cache = torch.empty(
    (n_layers, batch_size, context_size, n_kv, head_dim),
    dtype=torch.bfloat16,
    device=device,
)
v_cache = torch.empty(
    (n_layers, batch_size, context_size, n_kv, head_dim),
    dtype=torch.bfloat16,
    device=device,
)


def rope(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


def rms_norm(x, w):
    xf = x.float()
    return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def prefill(x, p, cos, sin, layer):
    B, S, _ = x.shape
    q = (x @ W[p + "q_proj.weight"].T).view(B, S, n_heads, head_dim)
    k = (x @ W[p + "k_proj.weight"].T).view(B, S, n_kv, head_dim)  # [B, S, H, D]
    v = (x @ W[p + "v_proj.weight"].T).view(B, S, n_kv, head_dim)

    q = rope(q, cos[:S, None, :], sin[:S, None, :])
    k = rope(k, cos[:S, None, :], sin[:S, None, :])
    k_cache[layer, :, :S, :, :] = k
    v_cache[layer, :, :S, :, :] = v

    o = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        is_causal=True,
        enable_gqa=True,
    )
    return o.transpose(1, 2).reshape(B, S, -1) @ W[p + "o_proj.weight"].T


def decode(x, p, cos, sin, kv_seq_lens, layer, batch_idx, mask):
    B = x.shape[0]
    q = (x @ W[p + "q_proj.weight"].T).view(B, 1, n_heads, head_dim)
    k = (x @ W[p + "k_proj.weight"].T).view(B, 1, n_kv, head_dim)
    v = (x @ W[p + "v_proj.weight"].T).view(B, 1, n_kv, head_dim)

    q = rope(q, cos, sin)
    k = rope(k, cos, sin)
    k_cache[layer, batch_idx, kv_seq_lens, :, :] = k[:, 0, :, :]
    v_cache[layer, batch_idx, kv_seq_lens, :, :] = v[:, 0, :, :]

    o = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k_cache[layer, :, :, :, :].transpose(1, 2),
        v_cache[layer, :, :, :, :].transpose(1, 2),
        attn_mask=mask,
        is_causal=False,
        enable_gqa=True,
    )
    return o.transpose(1, 2).reshape(B, 1, -1) @ W[p + "o_proj.weight"].T


def mlp(x, p):
    return (
        F.silu(x @ W[p + "gate_proj.weight"].T) * (x @ W[p + "up_proj.weight"].T)
    ) @ W[p + "down_proj.weight"].T


def forward(
    ids: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    batch_idx: torch.Tensor,
    mask_slots: torch.Tensor = None,
    is_prefill: bool = True,
):
    if is_prefill:
        x = W["model.embed_tokens.weight"][ids]  # [B, S, D=2048]
        for i in range(n_layers):
            p = f"model.layers.{i}."
            x = x + prefill(
                rms_norm(x, W[p + "input_layernorm.weight"]),
                p + "self_attn.",
                cos,
                sin,
                i,
            )
            x = x + mlp(rms_norm(x, W[p + "post_attention_layernorm.weight"]), p + "mlp.")
        return rms_norm(x, W["model.norm.weight"]) @ W["lm_head.weight"].T
    else:
        x = W["model.embed_tokens.weight"][ids]  # [B, S=1, D=2048], static for graphing
        cos = cos[kv_seq_lens, None, None, :]
        sin = sin[kv_seq_lens, None, None, :]
        lens = kv_seq_lens[:, None] + 1
        mask = (mask_slots[None, :] < lens)[:, None, None, :]  # to match [B, H, 1, S] shape of attn matrix

        for i in range(n_layers):
            p = f"model.layers.{i}."
            x = x + decode(
                rms_norm(x, W[p + "input_layernorm.weight"]),
                p + "self_attn.",
                cos,
                sin,
                kv_seq_lens,
                i,
                batch_idx,
                mask,
            )
            x = x + mlp(rms_norm(x, W[p + "post_attention_layernorm.weight"]), p + "mlp.")
        return rms_norm(x, W["model.norm.weight"]) @ W["lm_head.weight"].T


@torch.inference_mode()
def generate(prompt, max_new_tokens=512):
    tokenizer.pad_token = tokenizer.eos_token
    tokenized = tokenizer(prompt, padding=True, return_tensors="pt")
    ids = tokenized.input_ids.to(device)
    mask = tokenized.attention_mask
    kv_seq_lens = mask.sum(dim=-1).to(torch.long).to(device)

    inv_freq = 1.0 / (
        cfg.get("rope_theta", 10000.0)
        ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    )
    pos = torch.arange(context_size, device=device).float()
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos, sin = emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)
    batch_idx = torch.arange(batch_size, device=device)
    mask_slots = torch.arange(context_size, device=device)

    # warmup decode run for graphing
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    id_static = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = forward(id_static, kv_seq_lens, cos, sin, batch_idx, mask_slots, False)
    torch.cuda.current_stream().wait_stream(s)

    tokens = []
    # prefill
    next_id = forward(ids, kv_seq_lens, cos, sin, batch_idx, is_prefill=True)[
        batch_idx, kv_seq_lens - 1
    ].argmax(-1, keepdim=True)
    tokens.append(next_id)
    done = next_id[:, 0] == tokenizer.eos_token_id  # EoS reached?

    # decode
    id_static.copy_(next_id)
    with torch.cuda.graph(g):
        logits = forward(
            id_static,
            kv_seq_lens,
            cos,
            sin,
            batch_idx,
            mask_slots,
            is_prefill=False,
        )
    for _ in range(max_new_tokens - 1):
        g.replay()
        next_id = logits[:, -1].argmax(-1, keepdim=True)
        id_static.copy_(next_id)
        kv_seq_lens += 1
        tokens.append(next_id)
        done |= (
            next_id[:, 0] == tokenizer.eos_token_id
        )  # sequence remains done once EoS reached

        if done.all():  # wait until ALL sequences are EoS
            break
    
    out = torch.concat(tokens, dim=1)
    texts = []
    for row in out.tolist():
        if tokenizer.eos_token_id in row:
            row = row[: row.index(tokenizer.eos_token_id)]
        texts.append(tokenizer.decode(row))
    return texts


if __name__ == "__main__":
    prompts = ["How do you code?", "Where should I visit for a vacation?"]
    assert len(prompts) == batch_size
    gen = generate(prompts)

    for i in range(batch_size):
        print(f"Prompt {i}:")
        print(prompts[i] + gen[i])
        print("\n")
