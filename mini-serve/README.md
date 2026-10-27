# engine optimizations
change log of optimizations for each version of the engine

## v1
- no KV-caching
- only supports batch size == 1
- TODO: add benchmarks

## v2
- contiguous KV-caching
- static batching
- other optimizations:
  - `kv_seq_lens` is needed on device for the `cos` and `sin` slicing, but we also need the maximum seq. len. of all batches to create an appropriately sized mask. creating this mask based on the max (which is on device) requires a sync and D->H copy. it's also used for slicing the KV-cache for the SDPA call, so 2 more syncs and transfers.
    - `kv_seq_lens` is on device and was used to slice `cos` and `sin` without a device sync... why does using `max_seq_len` which is also on device to slice the KV-cache force a sync?
      - `max_seq_len` determines the actual shape of the KV-cache slice which has to be known on the CPU side, while the shape of the `cos`/`sin` slice with `kv_seq_lens` is already known and the actual *values* of the tensor are used for the gather kernel
    - possible solutions:
      - [x] keep a CPU copy
      - [ ] pass the full KV-cache length without slicing and use the mask (we can still set the appropriate mask without a sync because it's just a comparison kernel)
      - [ ] use a custom kernel that accepts the sequence length tensor directly
  - move `batch_idx` tensor creation outside of decode AND layer hotloops, is completely independent of either.
  - move `cos` and `sin` gather kernels outside of layer hotloop
  - move `mask` construction outside of layer hotloop

## v3
- CUDA graphs to minimize remaining kernel launch overheads
  - wraps a single decode step in a graph
  - to ensure static shapes, no more slicing KV-cache to max seq. len. of batches. this does force all of KV-cache to be passed to SDPA and uses the statically-shaped mask (e.g. `[1, max context size]`) instead to mask out invalid keys/values
- other changes: