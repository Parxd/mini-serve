"""Profile the decode step of mini-serve v2.

Usage: python mini-serve/profile_decode.py [path/to/vN.py] [--steps N] [--prompt-len N] [--trace out.json]
"""

import argparse

import importlib.util
import os
import time

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

parser = argparse.ArgumentParser()
parser.add_argument(
    "module", nargs="?", default=os.path.join(os.path.dirname(__file__), "v2.py")
)
parser.add_argument("--prompt-len", type=int, default=32)
parser.add_argument("--steps", type=int, default=128)
parser.add_argument("--profile-steps", type=int, default=5)
parser.add_argument("--trace", default=None)
args = parser.parse_args()

spec = importlib.util.spec_from_file_location("model", args.module)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
device = m.device
B = m.batch_size  # the KV cache is preallocated for this batch size
batch_idx = torch.arange(B, device=device)

inv_freq = 1.0 / (
    m.cfg.get("rope_theta", 10000.0)
    ** (torch.arange(0, m.head_dim, 2, device=device).float() / m.head_dim)
)
emb = torch.outer(torch.arange(m.context_size, device=device).float(), inv_freq)
emb = torch.cat([emb, emb], dim=-1)
cos, sin = emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


def decode_step(state):
    next_id, lens, lens_cpu = state
    next_id = m.forward(
        next_id,
        lens,
        cos,
        sin,
        batch_idx,
        is_prefill=False,
        max_seq_len_cpu=(lens_cpu + 1).max(),
    )[:, -1].argmax(-1, keepdim=True)
    lens += 1
    lens_cpu += 1
    return next_id, lens, lens_cpu


@torch.inference_mode()
def prefill():
    # equal-length random prompts
    ids = torch.randint(100, 30000, (B, args.prompt_len), device=device)
    lens = torch.full((B,), args.prompt_len, dtype=torch.long, device=device)
    lens_cpu = torch.full((B,), args.prompt_len, dtype=torch.long)
    next_id = m.forward(ids, lens, cos, sin, batch_idx, is_prefill=True)[:, -1].argmax(
        -1, keepdim=True
    )
    return next_id, lens, lens_cpu


@torch.inference_mode()
def time_decode():
    state = prefill()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        state = decode_step(state)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / args.steps * 1e3


time_decode()  # warmup
step_ms = time_decode()

with torch.inference_mode():
    state = prefill()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(args.profile_steps):
            state = decode_step(state)
        torch.cuda.synchronize()

events = prof.key_averages()
# Only count device-side events; CPU-side aten ops also report the time of the kernels they launch.
gpu_events = [e for e in events if e.device_type == DeviceType.CUDA]
gpu_ms = sum(e.self_device_time_total for e in gpu_events) / args.profile_steps / 1e3
kernels = sum(e.count for e in gpu_events) / args.profile_steps

print(f"\nmodule:            {args.module}")
print(f"batch / prompt:    {B} x {args.prompt_len} tokens, {args.steps} decode steps")
print(
    f"decode step:       {step_ms:.2f} ms  ({1000 / step_ms:.0f} tok/s per sequence, {B * 1000 / step_ms:.0f} tok/s total)"
)
print(
    f"GPU busy:          {gpu_ms:.2f} ms/step  ({100 * gpu_ms / step_ms:.0f}% of wall time)"
)
print(f"GPU ops:           {kernels:.0f} kernels/memcpys per step")
print(
    events.table(
        sort_by="self_device_time_total", row_limit=15, max_name_column_width=60
    )
)

if args.trace:
    prof.export_chrome_trace(args.trace)
    print(f"trace written to {args.trace}")
