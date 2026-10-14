# mini-serve
this is a unified repo containing various attention kernels with optimizations specifically for LLM serving meant for learning purposes. as this is for serving, they are currently all only forward passes. note that these are also only for GQA.

feature plans:
- [X] vanilla FA-2
- [ ] decode attention
- [ ] flash-decoding (split-KV)
- [ ] varlen for continuous batching
- [ ] contiguous & paged KV cache
- [ ] speculative decoding