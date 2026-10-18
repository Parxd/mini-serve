# mini-serve
this is a unified repo containing various attention kernels with optimizations specifically for LLM serving meant for learning purposes. as this is for *serving*, they are all forward passes. note that they also use GQA.

feature plans:
- [X] vanilla FA-2
- [ ] decode attention
- [ ] flash-decoding (split-KV)
- [ ] varlen for continuous batching
- [ ] with contiguous vs. paged KV caches