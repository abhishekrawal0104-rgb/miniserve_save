# Phase 1E — Batched paged attention (`paged_batched`): how it works

**Status (2026-12-04):** implemented, verified on CPU, and run on a Tesla T4 (Kaggle job
`p1e-batched`, commit `1421516`, 2026-12-04 03:54-04:35 UTC). Float32 correctness gates pass;
the float16 95% bar is **not met by either backend** (28/32 each, all divergences at ties).
Decode throughput at batch 64 rose from 73.3 to 748.8 output tokens/s.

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

## GPU results (Tesla T4, commit `1421516`)

### Correctness (`results/gpu_equivalence/`)

| Check | reference | paged_batched |
|---|---|---|
| HF float32: first token / identical sequences (gate 32/32) | 32 / 32 (run `20261204T035940Z`) | 32 / 32 (run `20261204T035946Z`) |
| HF float32: max logit diff before divergence | 1.4e-4 | 1.5e-4 |
| HF float16: identical sequences (bar 31/32) | **28/32, fails** (run `20261204T035759Z`) | **28/32, fails** (run `20261204T035805Z`) |
| NaN/inf in logits | none | none |

paged_batched vs reference (`backend_comparison.json` in the paged_batched runs):

| | identical sequences | max abs logit diff | RMS logit diff |
|---|---|---|---|
| float32 (gate <= 1e-3) | 32/32 | 1.79e-4 (passes) | 4.46e-6 |
| float16 (recorded only) | 28/32 | 0.105 | 7.22e-3 |

Float16 divergences against HF, all at near-ties (one side's gap 0, the other's 1 or 2 float16
steps): reference at prompts 3, 26, 27, 31 (positions 35, 44, 27, 36, as on 2026-12-03);
paged_batched at prompts 13, 20, 26, 27 (positions 4, 3, 44, 27). Prompts 13 and 20 split early
(token 3 and 4) because at those steps one system scored two tokens exactly equal.

All other GPU tests passed (13 passed, 2 failed in total): paged attention vs dense on CUDA for
both backends, the batched-vs-reference CUDA mixed uneven batches in float16 and float32, KV
sizing, last-token logits vs transformers.

### Profile (`results/profile_attention/20261204T040008Z`; synthetic 128-token prompts)

20 timed decode steps after 5 warm-up steps (contexts 133-150 tokens); counts are per step from
20 more profiled steps.

| | reference b1 | paged_batched b1 | reference b64 | paged_batched b64 |
|---|---|---|---|---|
| median step ms (p90) | 36.78 (37.53) | 40.29 (41.14) | 1126.56 (1153.55) | 52.45 (53.08) |
| aten ops | 6,840 | 6,166 | 131,822 | 6,810 |
| kernel launches | 1,719 | 1,552 | 29,510 | 1,628 |
| CUDA synchronize calls | 87.0 | 15.1 | 161.6 | 89.5 |
| CUDA memcpy calls | 226 | 36 | 2,159 | 181 |
| peak memory above steady state | 2.4 MiB | 2.1 MiB | 19.7 MiB | 132.3 MiB |
| KV in use | 2.06 MiB | 2.06 MiB | 129.94 MiB | 129.94 MiB |

SDPA implementation dispatched: `aten::_scaled_dot_product_attention_math` for both backends at
both sizes (no fused kernel). At b64 with paged_batched, two `bmm` and two elementwise kernels
called 960 times each (= 2 x 24 layers x 20 steps, the pattern of the math attention; inferred
from call counts, not labelled by the profiler) take ~314 of ~591 ms of recorded device time:
attention is still about half of the GPU time. Syncs: at b1 the reference makes 72 more per step
than paged_batched (87.0 vs 15.1), exactly its 3 `.tolist()` calls x 24 layers. At b64
paged_batched still makes 89.5, about one more per extra sequence, which fits the sampler's
per-request `.item()` (Part B, not changed); that attribution is inferred, not measured. Unexplained: at batch 1
the profile shows paged_batched slower than reference (40.29 vs 36.78 ms) while the sweep's
batch-1 decode steps are faster (median 30.88 vs 37.38 ms); the two differ in process, prompt
lengths and engine instance; not investigated further.

### Sweep (`results/m1_batch_sweep/20261204T040835Z` vs reference `20261203T221920Z`)

Same 192 documents, waves, repeats (3) and settings; only the backend differs. Median [95% CI].

| batch | output tok/s ref | output tok/s batched | TTFT ms ref | TTFT ms batched | decode tok/s per request ref | batched |
|---|---|---|---|---|---|---|
| 1 | 24.0 [23.9, 24.1] | 29.19 [29.15, 29.24] | 38.52 [38.34, 38.82] | 32.28 [32.13, 32.40] | 24.02 | 29.27 |
| 4 | 44.92 [44.91, 45.08] | 91.01 [90.92, 91.25] | 85.59 [85.07, 85.81] | 34.42 [34.07, 34.99] | 12.88 | 28.85 |
| 16 | 63.63 [63.59, 64.07] | 287.8 [287.0, 289.6] | 329.9 [313.3, 342.0] | 83.92 [83.16, 84.66] | 4.65 | 27.38 |
| 64 | 73.34 [73.03, 73.44] | 748.8 [748.4, 751.5] | 1921 [1462, 1962] | 302.2 [252.3, 310.2] | 1.351 | 19.46 |

- **Per-sequence decode cost** (least squares over all 45,003 decode-only steps in each
  `steps.jsonl`): reference 25.2 ms + 12.72 ms per sequence; paged_batched 30.9 ms + 0.257 ms
  per sequence. **Target (<= 1 ms) met.** Median decode step at 1/4/16/64 sequences: reference
  37.38 / 76.35 / 228.31 / 834.57 ms; paged_batched 30.88 / 31.48 / 33.10 / 48.88 ms.
- **Peak KV in use (raw bytes): identical** at every batch size: 2,752,512 / 7,471,104 /
  25,952,256 / 94,961,664.
- **Peak GPU memory allocated** (includes the 63,381-block pool in both): reference 12,869.0 /
  12,877.4 / 12,879.1 / 12,881.8 MiB; paged_batched 12,869.1 / 12,889.0 / 12,898.5 / 12,997.6 MiB,
  i.e. +0.1 / +11.6 / +19.4 / +115.8 MiB of temporary attention buffers.
- **Against the other systems at batch 64** (runs `20261203T231034Z`, `20261203T235448Z`): HF
  generate 919.7 output tok/s, vLLM 2,276.6; paged_batched 748.8.

![P1E sweep](../figures/p1e_batch_sweep.png)

## Limitations

- Temporary memory grows with batch and context: +115.8 MiB at batch 64 with English contexts
  (and 132.3 MiB above steady state in the profile). Every sequence in a group is padded to the
  longest context; longer and more uneven Indian-language contexts in P6 will cost more.
- SDPA runs its math implementation (explicit mask, GQA) and materialises the score matrix;
  attention is still about half of the GPU time at batch 64.
- The float16 bar (31/32) is not met by either backend; this is unchanged from before the phase.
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
