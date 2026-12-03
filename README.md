# mini-serve
unified repo containing various attention kernels with optimizations specifically for LLM serving for learning purposes. 

feature plans:
- [X] vanilla FA-2
- [X] decode attention
  - [X] non flash-decoding
  - [X] flash-decoding (split-KV)
- [ ] varlen for continuous batching
- [X] with contiguous vs. paged KV caches