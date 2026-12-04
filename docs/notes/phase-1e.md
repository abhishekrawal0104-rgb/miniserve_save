# Phase 1E — Batched paged attention (`paged_batched`): how it works

**Status (2026-12-04):** implemented and verified on CPU. GPU validation, profiling and the
benchmark sweep are prepared as one Kaggle job and have **not run yet** (the Kaggle login had
expired); every GPU number below is `TODO(run needed)`.

## Why

M1 (run `results/m1_batch_sweep/20261203T221920Z`) showed MiniServe's decode step growing by
about 13 ms per extra sequence: median 37.4 ms with 1 sequence, 834.6 ms with 64 (decode-only
steps in `steps.jsonl`). Counting PyTorch ops in one decode step of the tiny 2-layer model on
CPU (a probe, not a timing) put ~98% of the per-sequence growth in the reference attention:

| decode step, tiny model, CPU | reference: attention ops | paged_batched: attention ops |
|---|---|---|
| 1 sequence | 84 (42 per layer) | 122 (61 per layer) |
| 16 sequences | 862 (431 per layer) | 116 (58 per layer) |
| 64 sequences | 2,006 | 214 |

(The batched count at 64 includes the once-per-step plan, amortised over only 2 layers here;
Qwen has 24.)

## Call path

```
LLMEngine.step -> Scheduler.schedule -> ModelRunner.build_metadata
  -> AttentionMetadata.for_paged(query_lens, context_lens, block_tables, slot_mapping)
       device tensors + host = HostLayout(the same lists as Python tuples)
  -> model(...) -> 24 x DecoderLayer -> Attention -> backend.forward(layer, q, k, v, meta)
       PagedBatchedBackend.forward:
         cache.write_kv(layer, k, v, slot_mapping)          # identical to the reference
         plan = meta.plan_cache[...] or build_step_plan(meta.host, block_size, device)
         for group in plan.groups:                          # decode group, chunk group
             K, V = flat_k[slots], flat_v[slots]            # [G, L, Hkv, D] -> [G, Hkv, L, D]
             Q = q[rows]                                    # [G, Q, Hq, D] -> [G, Hq, Q, D]
             O = SDPA(Q, K, V, attn_mask=mask, enable_gqa=True)
             out[valid_rows] = O[valid_idx]
```

Shapes for Qwen2.5-0.5B: Hq = 14, Hkv = 2, D = 64. A decode group of 64 sequences with
contexts up to L tokens gathers `2 * 64 * L * 2 * 64` float16 values per layer (for L = 200:
6.6 MB, freed after the layer).

## Design choices and trade-offs

- **Two groups.** A step can hold a 400-token prefill chunk and 63 decodes. One padded batch
  would compute 64 x 400 query rows; two groups compute 63 + 400.
- **Plan on the CPU, once per step.** The scheduler already knows every length, so shapes and
  indices are computed without reading device tensors back (the reference calls `.tolist()`
  three times per layer, each a GPU wait). One packed copy moves the plan to the GPU.
- **Gather, then SDPA.** Simple and exact, but it copies every key of every sequence each
  layer, padded to the longest context in the group. A Triton kernel reading blocks in place
  would avoid both the copy and the padding; deferred until profiling says it is needed.
- **Masking.** Padded keys use slot 0 (a real, harmless slot) and are masked. Padded query rows
  still see key 0, so SDPA never gets a fully masked row (which would produce NaN); their
  outputs are discarded.
- **Reference unchanged.** It is the oracle for every test, and still the default.

## Tests

- `tests/test_paged_batched.py` (27): batched == reference (float32, atol 1e-5) and == float64
  dense attention for single prefill, chunked prefill (chunks 3/8/16), decodes, very uneven
  decode batches, mixed steps, multi-token queries, GQA 4/4, 4/2, 4/1, block sizes 1 and 16,
  contiguous tables, an empty step, the metadata requirement, plan built once per step, and 40
  random schedules (hypothesis).
- `tests/test_engine_backends.py` (12): greedy outputs of a `paged_batched` engine equal those
  of a `reference` engine exactly, for both tiny models at batch 1, 4 and 16 with chunked
  prefill; each engine's own backend is shown to have run; default, selection, rejection;
  run.json records requested and executed backend; a mismatch stops the run.
- GPU (`-m gpu`, pending): both backends against HF in float32 (gate 32/32) and float16 (bar
  95%, i.e. 31/32, unchanged); batched vs reference float32 logits within 1e-3; float16
  comparison recorded; CUDA mixed uneven batches on Qwen's head layout in float16 and float32.

## GPU results

| Check | Result | Run ID |
|---|---|---|
| HF float32, reference / paged_batched | `TODO(run needed)` | |
| HF float16 (bar 31/32), reference / paged_batched | `TODO(run needed)` | |
| batched vs reference, float32 max / RMS logit diff | `TODO(run needed)` | |
| SDPA implementation dispatched on the T4 | `TODO(run needed)` | |
| Decode step ms at 1 and 64 sequences, both backends | `TODO(run needed)` | |
| Marginal ms per extra sequence (target <= 1 ms; baseline ~13 ms) | `TODO(run needed)` | |
| Sweep throughput, TTFT, peak KV, peak GPU memory | `TODO(run needed)` | |

To produce them (one Kaggle job):

```
python scripts/kaggle_job.py run --job p1e-batched --cmd "python -m pytest -m gpu -s -v -rA tests/; python scripts/profile_attention.py; python scripts/gpu_run.py --config configs/experiments/m1_batch_sweep_batched.yaml"
```

## Limitations

- Temporary gather memory and wasted work grow with the spread of context lengths inside a
  group (every sequence is padded to the longest). Indian-language contexts in P6 are longer;
  the sweep and profile will show whether this matters.
- SDPA with an explicit mask may not use a fused kernel on the T4; the profile records which
  `aten::_scaled_dot_product_*` op ran.
- Not done in this phase: sampler and metadata-copy optimisations (Part B), Triton, CUDA
  graphs, fused QKV, making `paged_batched` the default.

## Likely interview questions

1. **What was slow, and how did you know?** The decode step grew ~13 ms per sequence; op counts
   showed the per-sequence Python loop in attention issued ~26 ops per sequence per layer.
2. **Why not just one padded batch?** Decodes would be padded to the longest prefill chunk in
   the step; separate decode and chunk groups keep padding small.
3. **How do you stop padding from changing results?** A boolean mask hides keys past each
   context and in the causal future; padded query rows are dropped; key 0 is always visible so
   no row is fully masked (NaN).
4. **Why build the plan on the CPU?** The lengths are already there; reading them from the GPU
   would make the CPU wait for the GPU in every layer.
5. **How is GQA handled?** `scaled_dot_product_attention(..., enable_gqa=True)`: 14 query heads
   share 2 KV heads without copying K/V seven times.
6. **How do you prove it is correct?** Exact match with the reference on many shapes, random
   schedules, identical greedy outputs end to end, and on the GPU the same HF gates as the
   reference plus a direct logit comparison.
7. **What does it cost in memory?** A temporary K/V gather per layer, `2*G*L*Hkv*D` elements;
   the persistent KV cache and its accounting are unchanged.
8. **Why not Triton straight away?** It cannot be tested on the CPU laptop, and the batched
   PyTorch path might be enough; the profile decides.
9. **How do you make sure a run really used the new backend?** run.json records requested and
   executed backend, and the run stops if they differ.
