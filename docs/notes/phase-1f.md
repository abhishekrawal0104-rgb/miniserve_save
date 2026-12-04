# Phase 1F — Float16 correctness diagnosis, batched sampler (Part B), fused SDPA option

**Status (2026-12-04, Tesla T4 on Kaggle):** the batched float16 gate (>= 31/32 identical
sequences against HF) is **BLOCKED**: every MiniServe configuration scores 28/32, and so does
HF itself when it batches. Root cause found and reproduced (below). Float32 gates pass for all
paths. Part B is in and measured. A fused attention kernel is available as an opt-in that is
faster but fails the float16 one-prompt-at-a-time guard. `reference` remains the default.

## 1. Float16: root cause

The gate compares MiniServe running all 32 prompts in one batch with HF running one prompt at
a time. Float16 matmul results depend on how many rows the matmul has.

| Evidence | Result | Run |
|---|---|---|
| HF float16, all prompts in one padded batch, vs HF one at a time | **28/32** | fp16_diagnosis `20261204T084828Z` |
| HF float16 eager attention vs HF sdpa | 29/32 | same |
| MiniServe paged_batched, one prompt at a time, vs HF | **32/32**, max logit diff **0** | gpu_equivalence `20261204T141705Z` |
| MiniServe reference, one prompt at a time | 32/32, max logit diff 0 | `20261204T141550Z` |
| MiniServe batched (reference / paged_batched) | 28/32 / 28/32 | `20261204T141157Z` / `…141204Z` |
| paged_batched with attention computed in float32 | 28/32, same 4 divergences | `20261204T084828Z` |
| Row 0 of `linear(X[:M])` vs `linear(X[:1])`, Qwen layer shapes, M = 2..64 | differs for every shape (q, gate, down, lm_head; k_proj from M = 32), by 1 float16 step | fp16_diagnosis `20261204T102902Z` |
| Same with `allow_fp16_reduced_precision_reduction = False` | still differs; HF itself then moves to 30/32 vs its default; MiniServe 27-29/32 | same |

Mechanism: with one row cuBLAS runs a matrix-vector kernel (`gemv2T_kernel`, seen in the
batch-1 profiles), with several rows a tensor-core GEMM (`turing_fp16_s1688gemm`, batch 64);
they sum in different orders, so a row's float16 result changes with the batch. Every
divergence sits at a tie: one side's two top logits are exactly equal (gap 0) and the other's
differ by one or two float16 steps (0.0156 / 0.0312).

All implementations are equally close to float32 (error of each system's float16 logits
against float32 HF logits on the same tokens, run `20261204T084828Z`): RMS 0.00857 (HF),
0.00861 (HF batched), 0.00903 (MiniServe reference), 0.00902 (paged_batched); argmax agreement
with float32 0.9966-0.9976.

Not done (out of scope): batch-invariant matmul kernels, the only route to passing this gate
while batching. The gate and its threshold are unchanged. A one-prompt-at-a-time float16 guard
was added next to it (not instead): it passes 32/32 for both default paths.

## 2. Part B: batched sampler

`Sampler.sample` now handles rows by kind: one argmax and one host copy for greedy rows; one
batched `log_softmax` + gather and one host copy for forced rows; sampled rows unchanged
(per-request seeded generators). Tokens and log-probs equal the old per-row code (CPU tests,
incl. ties and mixed batches; GPU gates unchanged: same divergences as before).

Profile, same session, 3 interleaved repeats, synthetic 128-token prompts
(`profile_attention/20261204T103842Z`; old sampler kept in the profiler as `LegacySampler`):

| paged_batched, math SDPA | old sampler | new sampler |
|---|---|---|
| CUDA syncs per step in the sampler, b64 | 39.2 | 2.0 |
| CUDA syncs per step in total, b64 | 89.5 | 52.3 |
| median decode step, b64 (repeats) | 51.98 (51.96, 51.98, 52.58) ms | 45.93 (46.14, 45.71, 45.93) ms |
| median decode step, b1 | 40.16 ms | 39.79 ms |

Sweep: batch 64 output tokens/s 748.8 (`m1_batch_sweep/20261204T040835Z`, before) -> 799.7
(`20261204T113732Z`, after; different Kaggle sessions) and 773.9 (`20261204T141834Z`, a third
session): cross-session variation of a few percent.

## 3. Fused attention (opt-in `engine.attention_kernel: efficient`)

On the T4 with PyTorch 2.11 (probe in `20261204T084828Z`): flash and cuDNN attention are not
available; the memory-efficient kernel runs only when K and V have as many heads as Q (no GQA),
so the backend expands K/V (`repeat_interleave`) and forces that kernel; where it cannot run,
forward raises (no fallback).

| | default (math SDPA) | efficient (fused) | runs |
|---|---|---|---|
| HF float32 identical | 32/32 | 32/32 | `20261204T141359Z`, `…141406Z` |
| vs reference, float32 max / RMS logit diff | 1.79e-4 / 4.46e-6 | 1.37e-4 / 6.19e-6 | same |
| HF float16 batched (bar 31/32) | 28/32 | 28/32 | `…141204Z`, `…141211Z` |
| HF float16 one prompt at a time | 32/32 | **27/32** | `…141705Z`, `…141815Z` |
| output tok/s b1 / b4 / b16 / b64 (same session) | 27.78 / 87.14 / 277.5 / 773.9 | 29.84 / 93.75 / 303.4 / 895.0 | `m1_batch_sweep/20261204T141834Z`, `…144654Z` |
| median decode step b1 / b64 | 32.56 / 44.46 ms | 30.26 / 35.00 ms | same |
| per extra sequence (least squares) | 0.172 ms | 0.079 ms | same |
| peak GPU memory b64 | 12,997.6 MiB | 12,956.6 MiB | same |
| peak KV in use (bytes) | identical at every batch size | identical | same |

The fused kernel is 15.6% faster at batch 64 and uses less memory, but its float16 rounding
differs from HF's even at batch 1 (27/32 vs 32/32), so it is not validated for float16.

## 4. Batch-1 timing conflict (phase 1E)

Same configuration, same session, interleaved repeats (`profile_attention/20261204T103842Z`):
reference at batch 1 measured 36.20 ms in its first measurement (cold GPU) and 45.88-46.39 ms
in the other five. Batch-1 step time therefore varies by more than 25% with GPU state; the
earlier single profile (`20261204T040008Z`: batched 40.29 vs reference 36.78 ms) is within that
noise. Under repeats, paged_batched (median 39.79 ms) is faster than reference (46.01 ms).
nvidia-smi read before/after each measurement showed 1,300-1,500 MHz before and 585 MHz after
every time, so it does not show the clock during the timed window; the cause of the variation
is not established.

## 5. Default and validation

`reference` stays the default. `src/miniserve/attention/validation.py` lists, per executed
backend and dtype, which GPU gates passed, with run IDs; every run.json records it as
`attention_validation`, and a run whose combination has not passed logs a warning. Float32:
passed for reference, paged_batched, paged_batched_efficient. Float16: not passed for any.

## Interview questions

1. **Why can't the engine match HF exactly in float16 when batching?** Matmul results depend on
   the number of rows (different cuBLAS kernels, different summation order); near-ties flip.
   HF fails the same test against itself when it batches.
2. **How did you prove it is not a bug?** One prompt at a time the engine's logits equal HF's
   bit for bit (max difference 0, 32/32); float32 matches 32/32; every float16 divergence is a
   tie; both implementations are equally close to float32.
3. **Why not lower the threshold?** It is a project gate; the result is reported as blocked
   with evidence, and a separate one-at-a-time guard catches real regressions.
4. **What did Part B change?** One host copy per kind of row per step instead of one per
   request: 39.2 -> 2.0 sampler syncs per step at batch 64, decode step -11.6%.
5. **Why is the fused kernel opt-in only?** It is faster (+15.6% at batch 64) but rounds
   differently from HF even at batch 1 (27/32), so it fails a correctness guard.
6. **Why expand K/V for the fused kernel?** The memory-efficient kernel needs equal Q and K/V
   head counts; GQA is only supported by the math kernel here.
7. **How do you keep cross-session numbers honest?** Same-session A/B where it matters
   (profiles with interleaved repeats, both sweeps in one job), and run IDs on every number.
