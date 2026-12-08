# M1 — MiniServe vs HF generate vs vLLM on one T4 (batch-size sweep)

**Result in one line:** MiniServe's paged KV cache holds the same memory as vLLM's and half of
HF's at batch 64, but its reference attention path is slow and barely scales with batch size
(73 output tokens/s at batch 64, against 920 for HF and 2,277 for vLLM).

## Runs

| System | Run ID | Commit | Software |
|---|---|---|---|
| MiniServe | `results/m1_batch_sweep/20261203T221920Z` | `a63ff96` | attention `paged_reference`, torch 2.11.0+cu130 |
| HF generate | `results/m1_batch_sweep/20261203T231034Z` | `a63ff96` | `hf_sdpa`, transformers 5.20.2, torch 2.11.0+cu130 |
| vLLM | `results/m1_batch_sweep/20261203T235448Z` | `66b07c6` | vLLM 0.6.6.post1, `vllm_xformers`, CUDA graphs on, torch 2.5.1+cu124, Python 3.12.3 |

All three: Tesla T4 on Kaggle, float16, Qwen2.5-0.5B-Instruct at revision `7ae5576`, the same
192 English documents from IndicGenBench FLORES-IN (3 prompt sentences, 2 forced output
sentences, raw completion, greedy, EOS ignored), block size 16, `max_num_seqs` 64, token
budget 512, chunked prefill. Waves of B requests are submitted at one instant; the next wave
starts when the previous one has finished; one untimed warm-up wave per B; 3 repeats.
Configs: `configs/experiments/m1_batch_sweep{,_hf,_vllm}.yaml`. The commits differ only in
the vLLM environment set-up (`scripts/vllm_job.sh`, `requirements-vllm.txt`), not in code
that MiniServe or HF ran.

Equivalence before benchmarking (same T4, commit `e62aa75`): float32 engine output equals HF
on 32/32 prompts over 64 tokens, max |logit difference| 1.4e-4 (run
`results/gpu_equivalence/20261203T190417Z`); float16 28/32, all four divergences at float16
ties (run `results/gpu_equivalence/20261203T190240Z`).

## Results

Median [95% bootstrap CI]. TTFT and decode tokens/s are per request (n = 576 per cell);
output tokens/s, answers/s and peak KV are one value per repeat (n = 3).

| batch | system | TTFT ms | decode tok/s per request | output tok/s | answers/s | peak KV MiB |
|---|---|---|---|---|---|---|
| 1 | MiniServe | 38.5 [38.3, 38.8] | 24.0 [24.0, 24.1] | 24.0 [23.9, 24.1] | 0.44 [0.44, 0.44] | 2.62 [2.62, 2.62] |
| 1 | HF generate | 37.1 [36.9, 37.2] | 32.1 [32.0, 32.1] | 31.9 [31.9, 32.0] | 0.58 [0.58, 0.58] | 2.46 [2.46, 2.46] |
| 1 | vLLM | 21.1 [20.9, 21.4] | 144.0 [143.0, 148.0] | 137.9 [137.6, 142.3] | 2.51 [2.51, 2.59] | 2.62 [2.62, 2.62] |
| 4 | MiniServe | 85.6 [85.1, 85.8] | 12.9 [12.8, 13.0] | 44.9 [44.9, 45.1] | 0.82 [0.82, 0.82] | 7.12 [7.12, 7.12] |
| 4 | HF generate | 33.1 [32.9, 33.2] | 33.8 [33.6, 33.9] | 106.1 [105.3, 106.5] | 1.93 [1.92, 1.94] | 9.84 [9.84, 9.84] |
| 4 | vLLM | 21.7 [21.5, 21.8] | 142.8 [142.7, 143.0] | 437.2 [436.6, 437.7] | 7.97 [7.96, 7.98] | 7.31 [7.31, 7.31] |
| 16 | MiniServe | 329.9 [313.3, 342.0] | 4.7 [4.6, 4.7] | 63.6 [63.6, 64.1] | 1.16 [1.16, 1.17] | 24.75 [24.75, 24.75] |
| 16 | HF generate | 90.0 [87.0, 98.4] | 32.9 [32.8, 32.9] | 335.6 [335.0, 336.5] | 6.12 [6.11, 6.13] | 44.06 [44.06, 44.06] |
| 16 | vLLM | 63.5 [63.0, 64.0] | 112.4 [112.1, 112.7] | 1175.7 [1175.0, 1175.9] | 21.43 [21.42, 21.44] | 25.12 [25.12, 25.12] |
| 64 | MiniServe | 1920.8 [1462.0, 1961.7] | 1.4 [1.3, 1.4] | 73.3 [73.0, 73.4] | 1.34 [1.33, 1.34] | 90.56 [90.56, 90.56] |
| 64 | HF generate | 484.7 [470.1, 491.6] | 30.4 [30.1, 30.5] | 919.7 [919.3, 919.8] | 16.77 [16.76, 16.77] | 181.50 [181.50, 181.50] |
| 64 | vLLM | 188.8 [160.9, 191.6] | 55.3 [54.8, 55.8] | 2276.6 [2275.3, 2281.6] | 41.50 [41.48, 41.59] | 91.50 [91.50, 91.50] |

![MiniServe vs HF generate vs vLLM by batch size](../figures/m1_batch_sweep.png)

Figure: `docs/figures/m1_batch_sweep.png`, drawn by `scripts/plot_batch_sweep.py` from the
three runs' `summary.json`.

## What it shows

1. **Paged KV memory works.** Peak KV in use is the same for MiniServe and vLLM at every batch
   size (90.56 vs 91.50 MiB at batch 64; both measured as blocks in use right after a
   scheduling decision). HF, which pads each wave to its longest prompt and keeps every row
   until the longest output ends, holds 181.50 MiB at batch 64: twice as much.
2. **MiniServe's speed is the problem.** Output tokens/s at batch 64: vLLM 31x MiniServe, HF
   12.5x. At batch 1, vLLM is 5.7x MiniServe and HF 1.3x.
3. **Why: a cost per sequence per step.** MiniServe's step trace (run 20261203T221920Z,
   `steps.jsonl`, decode-only steps) has median step times of 37.4 ms with 1 sequence,
   76.4 ms with 4, 228.3 ms with 16 and 834.6 ms with 64: about 13 ms more for every extra
   sequence. The reference attention (`attention/reference.py`) loops over sequences in
   Python in every layer, with about 15 small GPU operations per sequence per layer, and
   calls `.tolist()` three times per layer (each one waits for the GPU).
4. **Peak GPU memory is not comparable across systems.** MiniServe allocates its KV pool up
   front (`kv_fraction` 0.9: 63,381 blocks; peak allocated 12,869.0 to 12,881.8 MiB across
   batch sizes), vLLM the same way (63,369 blocks; not reported), HF on demand (968.2 MiB at
   batch 1 to 1,435.7 MiB at batch 64).

## Consequence for the research questions

With a per-sequence overhead this large, a request's decode cost in MiniServe is mostly a
fixed charge per step, not a function of its context length. That would hide part of the
token tax RQ1 measures (longer KV contexts for Indian languages) and bias the RQ3 scheduler
experiments. A batched attention path (planned in ARCHITECTURE as the optional Triton decode
kernel; also in DECISIONS "Ideas") should come before P6. That is performance work and needs
a plan and approval first.

## Open items

- The float16 acceptance bar (>= 95% identical sequences) is still unmet (28/32) because of
  ties; float32 matches fully. Whether to keep the bar as is or count ties is the human's call.
- The approved latency/throughput configs (`m1_english_baseline*.yaml`) were not run; the
  sweep's batch-1 waves cover the isolated-request case.

## Likely interview questions

1. **Why waves of B instead of a request rate?** HF `generate` cannot batch continuously; waves
   give all three systems the same, simple workload at a known batch size.
2. **How do you measure KV memory fairly across a paged and a padded system?** Bytes holding
   tokens at the busiest moment: blocks in use right after scheduling for MiniServe and vLLM,
   the cache tensors at the end of `generate` for HF (padding included, because HF pays for it).
3. **Why do MiniServe and vLLM agree on KV memory but not on speed?** Memory depends on the
   block manager (same design); speed depends on the attention kernel and launch overhead.
4. **Why is vLLM's batch-1 decode 4.5x faster than HF?** CUDA graphs remove per-step launch
   overhead, which dominates a 0.5B model at batch 1.
5. **Why does vLLM's per-request decode speed fall with batch size while its total rises?**
   Each step does more work; per request it gets slower, but 64 requests share each step.
6. **What does the 13 ms per sequence tell you?** The cost is in Python and kernel launches per
   sequence, not in arithmetic: the fix is batching the attention across sequences.
7. **Why compare against float32 for correctness?** Float16 rounding creates exact ties; in
   float32 the engine matches HF on every token, so the float16 differences are rounding.
8. **Why is peak GPU memory not a fair comparison?** Paged engines reserve their pool up front;
   only "KV bytes in use" compares like with like.

## Update 2026-12-04: phase 1E, `paged_batched` attention

The same sweep with only `engine.attention_backend: paged_batched`
(`results/m1_batch_sweep/20261204T040835Z`, commit `1421516`, Tesla T4; details and correctness
in `docs/notes/phase-1e.md`). Output tokens/s, median [95% CI]:

| batch | MiniServe reference (`20261203T221920Z`) | MiniServe paged_batched (`20261204T040835Z`) | HF generate | vLLM |
|---|---|---|---|---|
| 1 | 24.0 [23.9, 24.1] | 29.19 [29.15, 29.24] | 31.9 [31.9, 32.0] | 137.9 [137.6, 142.3] |
| 4 | 44.9 [44.9, 45.1] | 91.01 [90.92, 91.25] | 106.1 [105.3, 106.5] | 437.2 [436.6, 437.7] |
| 16 | 63.6 [63.6, 64.1] | 287.8 [287.0, 289.6] | 335.6 [335.0, 336.5] | 1175.7 [1175.0, 1175.9] |
| 64 | 73.3 [73.0, 73.4] | 748.8 [748.4, 751.5] | 919.7 [919.3, 919.8] | 2276.6 [2275.3, 2281.6] |

The per-sequence decode cost fell from 12.72 to 0.257 ms per sequence per step (least squares
over each run's decode-only steps); peak KV in use is byte-identical to the reference run.
MiniServe is now within 1.23x of HF generate at batch 64 (919.7 / 748.8) and 3.04x behind vLLM.

![P1E sweep](../figures/p1e_batch_sweep.png)
