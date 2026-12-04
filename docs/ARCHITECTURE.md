# MiniServe — Architecture

This document is the design reference. `CLAUDE.md` holds the rules, `docs/ROADMAP.md` the plan.
Section numbers are referenced from other files; keep them stable.

## 1. Goals and non-goals

**Goals**

- A correct, readable inference engine: paged KV cache, continuous batching with chunked prefill,
  pluggable scheduling policies, forced and speculative decoding, int8 weight quantization.
- A measurement harness that compares languages on *identical content* and reports every cost
  per English-equivalent word (EEW, §8).
- A content-fair scheduler (CF-VTC, §6.4) evaluated against FCFS, shortest-job-first and the
  token-fair Virtual Token Counter.
- Results that survive a cross-check in vLLM (§8.7).

**Non-goals**

Multi-GPU and tensor parallelism, LoRA serving, prefix caching (stretch only), a hardened public
API, and matching vLLM's speed. Reaching a fraction of vLLM's throughput is fine if reported
honestly.

## 2. System overview

```mermaid
flowchart LR
  subgraph Bench["bench/ — experiments"]
    D["Parallel data<br/>FLORES+ · IndicGenBench · IN22"] --> W["Workload builder<br/>items → requests, EEW,<br/>Poisson arrivals, clients"]
  end
  W -->|"requests: lang, client, prompt ids, forced ids, arrival"| ENG
  subgraph ENG["LLMEngine.step() loop"]
    S["Scheduler<br/>budgets · chunked prefill · preemption"] <--> P["Policy<br/>FCFS · SJF · VTC-token · CF-VTC"]
    S <--> BM["BlockManager<br/>block tables · free list"]
    S -->|SchedulerOutput| MR["ModelRunner<br/>flatten batch → tensors"]
    MR --> M["Model<br/>Llama-architecture decoder"]
    M --> A["Paged attention<br/>PyTorch reference · Triton (opt.)"]
    A <--> KV[("KV cache pool<br/>blocks × B × kv_heads × d")]
    MR --> SM["Sampler<br/>greedy · forced · spec verify"]
    SM -->|tokens, timestamps| S
  end
  SIM["sim/ step-time model<br/>(replaces ModelRunner on CPU)"] -.-> S
  ENG --> R[("results/exp/run_id/<br/>raw.jsonl · summary.json")]
  V["vLLM cross-check<br/>(separate env)"] --> R
  R --> RP["bench/report.py<br/>tables · figures · RESULTS.md"]
```

The workload builder turns aligned items into requests. The engine runs one scheduling step at a
time: the scheduler picks decodes and prefill chunks under a token budget, the model runner
executes them against the paged KV cache, and the sampler appends tokens. Every request records
timestamps and token counts, never text. The simulated backend replaces only the model runner, so
scheduling code is identical on CPU and GPU.

## 3. Request lifecycle

```mermaid
stateDiagram-v2
  [*] --> WAITING: arrival
  WAITING --> PREFILLING: admitted by policy (first chunk)
  PREFILLING --> PREFILLING: next chunk
  PREFILLING --> DECODING: prompt complete, first token sampled
  DECODING --> DECODING: one token (or k+1 with speculation)
  PREFILLING --> WAITING: preempted (blocks freed, recompute)
  DECODING --> WAITING: preempted (blocks freed, recompute)
  DECODING --> FINISHED: EOS · max_new_tokens · forced ids exhausted
  FINISHED --> [*]
```

`Request` fields (dataclass in `scheduler/request.py`): `request_id`, `client_id`, `lang`,
`item_id`, `prompt_ids`, `forced_output_ids | None`, `max_new_tokens`, `output_ids`,
`num_computed_tokens`, `eew_in`, `eew_out` (when known), `arrival_ts`, `first_scheduled_ts`,
`first_token_ts`, `finish_ts`, `num_preemptions`, `spec_proposed`, `spec_accepted`.
A preempted request keeps its generated tokens and recomputes the KV for prompt + output.

## 4. Model layer

- One implementation, `models/llama_like.py`, covers Llama 3.x and Qwen2/2.5: token embedding →
  N × [RMSNorm → attention (q, k, v projections with bias for Qwen2, RoPE, grouped-query
  attention, o_proj) → residual → RMSNorm → SwiGLU MLP → residual] → final RMSNorm → lm_head
  (tied to the embedding when the config says so).
- RoPE supports the default form and the `llama3` scaling variant used by Llama 3.x. Compute
  `inv_freq` the same way `transformers` does and test it numerically against `transformers`.
- Forward runs on a **flattened, token-major batch**: all new tokens of all sequences in the step
  are concatenated (no padding). Signature: `forward(input_ids[T], positions[T], meta) -> hidden[T, H]`,
  then `compute_logits(hidden[selected_rows])` only for rows that need a next token.
- Weights load from `safetensors` files (`huggingface_hub.snapshot_download`), with explicit name
  mapping, dtype cast and device placement. Pin model revisions in `configs/models/*.yaml`.
- `models/registry.py` maps the config's `architectures` to an implementation and raises a clear
  error for anything unsupported. Other architectures (for example Gemma 3) are measured only
  through vLLM or `transformers` and labelled as such.

## 5. KV cache and attention

### 5.1 Layout

- Per layer: `k_cache` and `v_cache` of shape `[num_blocks, B, n_kv_heads, head_dim]`
  (default `B = 16`), dtype float16 on GPU, float32 in CPU tests.
- A token's **slot** is `block_id * B + offset`. New keys and values are written with one scatter
  per layer using the step's `slot_mapping`.

### 5.2 BlockManager API

```text
can_allocate(req, n_tokens) -> bool        allocate(req, n_tokens)
append_slots(req, n) -> bool                free(req)
truncate(req, new_len)   # speculative rollback
num_free_blocks() -> int                    block_table(req) -> list[int]
```

Invariants (tested): no block is owned by two live requests (no prefix sharing in v1); a
request's table length equals `ceil(len / B)`; freed blocks return to the free list; a small
watermark of free blocks is kept to avoid thrashing.

### 5.3 Memory sizing

`bytes_per_block = 2 * n_layers * B * n_kv_heads * head_dim * bytes_per_elem`.
After loading weights and running one dummy forward at the maximum batch, set
`num_blocks = floor(free_bytes * kv_fraction / bytes_per_block)`. For capacity experiments set an
explicit `kv_budget_bytes` instead, so the constraint binds and is identical across models and
languages.

### 5.4 Attention backends

- **Reference (`attention/reference.py`, always available).** For each sequence, gather K/V for
  positions `[0, context_len)` through its block table, then run scaled dot-product attention for
  its `query_len` new positions with a causal mask offset by `context_len - query_len`. Handles
  prefill chunks, decodes and speculative verification (query length k+1) with one code path.
  Grouped-query attention expands KV heads to match query heads (or uses SDPA's GQA support).
- **Batched (`attention/batched.py`, `engine.attention_backend: paged_batched`, phase 1E).**
  The same contract and results as the reference without its per-sequence loop. A step's
  sequences form a decode group (query 1) and a chunk group (query > 1: prefill chunks,
  multi-token queries), so decodes are never padded to a long chunk. On the first layer of a
  step the backend builds, on the CPU from `AttentionMetadata.host` (lengths and block tables
  kept as Python values by `for_paged`): a padded slot table `[G, L]`, a boolean mask
  `[G, 1, Q, L]` (key `p` visible to query `j` iff `p < context_len` and
  `p <= context_len - query_len + j`) and each query's row; one packed host-to-device copy;
  cached in `meta.plan_cache` for the other layers. Per layer: write the new K/V (as the
  reference), gather K/V for the whole group with one index op, gather the queries, one SDPA
  call with `enable_gqa=True`, copy valid rows out. Padded keys are masked; padded query rows
  are computed and dropped; key 0 is always visible, so no row is fully masked. Temporary
  memory per layer: the gathered K and V, `2 * G * L * Hkv * D` elements; the persistent cache
  is untouched. `reference` remains the default; run.json records
  `attention_backend_requested` and the backend that ran, and a mismatch stops the run.
  `engine.attention_kernel: efficient` (opt-in, paged_batched only) expands K/V to the query
  heads and forces SDPA's memory-efficient kernel (reported as `paged_batched_efficient`;
  an error where it cannot run). `attention/validation.py` records which GPU gates each
  backend and dtype have passed (run.json `attention_validation`); see docs/notes/phase-1f.md.
- **Triton decode kernel (`attention/triton_decode.py`, optional, Linux + CUDA).** One program per
  (sequence, head), iterating over the block table with an online softmax. Must match the
  reference within tolerance; used only when importable, and the backend is recorded per run.
- **CUDA graphs for decode (stretch).** Capture decode steps for a few fixed batch sizes to cut
  Python overhead, which dominates for 1B-scale models.

## 6. Scheduler and policies

### 6.1 Configuration

`max_num_seqs`, `max_num_batched_tokens` (token budget per step), `chunked_prefill = true`,
`policy`, `preemption = "recompute"`, `watermark`.

### 6.2 Step algorithm (stall-free batching, after Sarathi-Serve)

1. **Decodes first.** For each running request in the policy's order, reserve slots for one new
   token (k+1 with speculation). If blocks run out, preempt the policy's chosen victim, free its
   blocks and return it to WAITING.
2. **Budget.** `remaining = max_num_batched_tokens - decode_tokens`.
3. **Prefill chunks.** Continue requests that are mid-prefill, then admit WAITING requests in the
   policy's order while `remaining`, `max_num_seqs` and free blocks allow. Each gets
   `chunk = min(prompt tokens left, remaining)`.
4. Return `SchedulerOutput(decodes, prefill_chunks, preempted)`.
5. After execution: `policy.on_tokens_processed(req, n_prefill, n_decode)`; finished requests are
   freed.

Long Hindi prompts therefore cannot stall ongoing decodes; they are split into chunks.

### 6.3 Policy interface

```text
on_arrival(req)                       order_waiting(waiting) -> list[Request]
order_running(running) -> list        select_victim(running) -> Request
on_tokens_processed(req, n_prefill, n_decode)
```

### 6.4 Policies

| Policy | Admission order | Preemption victim | Purpose |
|---|---|---|---|
| FCFS | arrival time | latest arrival | baseline, vLLM-like |
| SJF-tokens | fewest prompt tokens | longest remaining | shows how length-based tricks penalise high-token languages |
| VTC-token | client with the smallest counter | client with the largest counter | token-level fairness (Sheng et al., OSDI 2024) |
| **CF-VTC** | same as VTC, counters in EEW | same as VTC | **the twist**: content-fair across languages |

**VTC mechanics.** Each client `u` has a counter `c_u`. Admission takes the next request of the
backlogged client with the smallest counter. When a client becomes active again after an idle
period, its counter is lifted to at least the minimum counter among active clients, so it cannot
bank credit while idle (follow the paper's Algorithm 2 exactly and cite it). Service updates:

```text
VTC-token:  c_u += w_in * n_prefill + w_out * n_decode
CF-VTC:     c_u += kappa[lang, tokenizer] * (w_in * n_prefill + w_out * n_decode)
```

`kappa` is EEW per token for that language and tokenizer, read from a calibration file produced
by the RQ1 tokenizer study, so no reference text is needed at serve time. With `kappa = 1` for
every language, CF-VTC must reduce exactly to VTC-token (unit test). `w_in` and `w_out` are
configurable; justify the chosen values in `docs/DECISIONS.md`.

**What "fair" means here.** VTC-token equalises tokens served per backlogged client, which gives
a Hindi user fewer answers per second because each answer needs more tokens. CF-VTC equalises
English-equivalent words served. Neither directly equalises latency, so report both service
rates and latency per EEW (§8.4). Do not claim CF-VTC inherits VTC's fairness bound; test the
behaviour instead.

**Clients.** Every request has a `client_id`. Workloads assign clients to languages (for example
10 Hindi users and 10 English users); results are reported per client and aggregated by
language.

## 7. Decoding modes and quantization

### 7.1 Free and forced decoding

- **Free decoding:** greedy for experiments; temperature and top-p (seeded) available.
- **Forced decoding:** the request carries `forced_output_ids`. Each decode step runs the model
  normally, records the log-probability of the forced token, then appends the forced token
  instead of the sampled one. Decode work then depends only on tokenization, because the content
  is identical across languages. The recorded log-probabilities give NLL for the quantization
  study.
- Stop conditions: EOS (free decoding only), `max_new_tokens`, forced ids exhausted.

### 7.2 Speculative decoding

- The draft model runs in its own engine instance with its own KV cache and **must share the
  target's tokenizer**. Pairs: Qwen2.5-0.5B-Instruct → Qwen2.5-1.5B/3B-Instruct;
  Llama-3.2-1B → Llama-3.2-3B (gated).
- The draft proposes `k` tokens greedily. The target verifies them in one forward pass with query
  length `k+1`. Greedy acceptance keeps the longest prefix where the target's argmax equals the
  draft token, then appends the target's own token (the correction, or the bonus token if all
  `k` match). Rejection sampling for temperature > 0 is a stretch goal.
- Rollback: `BlockManager.truncate` both caches to the accepted length.
- Metrics: proposed, accepted, acceptance rate `alpha`, mean accepted length `tau`, wall time.
- Experiments use **free greedy generation on an EN→X translation task**, with HI→EN as the
  control whose output is English. Forced decoding would measure draft–reference agreement,
  which is the wrong quantity.
- Exactness test: greedy output with speculation equals greedy output without it, token for token.

### 7.3 Quantization

- **int8 weight-only** (`quant/int8_linear.py`): symmetric per-output-channel scales,
  dequantised inside the matmul. The goal is memory and quality measurement, not speed.
- **int4** through an existing library (for example bitsandbytes NF4 via `transformers`), used
  only for quality comparison and labelled as such.
- Quality per language: change in NLL per EEW on forced reference continuations (cheap, paired
  and comparable across languages), plus chrF on a small EN→X translation subset.

## 8. Measurement

### 8.1 Data and languages

- Parallel corpora: FLORES+ (`openlanguagedata/flores_plus`, gated, CC BY-SA 4.0, no re-hosting),
  Google's IndicGenBench FLORES-IN (`google/IndicGenBench_flores_in`, CC BY-SA 4.0), IN22-Gen
  (`ai4bharat/IN22-Gen`, CC BY 4.0) and IN22-Conv (gated, conversational). Data lives in `data/`
  (git-ignored).
- Tokenizer study (CPU): `eng_Latn, hin_Deva, ben_Beng, tam_Taml, tel_Telu, mar_Deva, guj_Gujr,
  kan_Knda, mal_Mlym, ory_Orya, pan_Guru, urd_Arab, asm_Beng`.
- Serving experiments (GPU time is limited): English, Hindi, Bengali, Tamil, Telugu.

### 8.2 English-equivalent words (EEW)

For aligned item `i`, `EEW(i)` is the number of whitespace-separated words in its English
version. Content is identical across languages, so any cost divided by EEW is comparable. Record
native words and characters too, for transparency.

### 8.3 Building requests

Group consecutive aligned sentences from the same source article into documents. Prompt = the
first `p` sentences in language L; forced output = the next `q` sentences in L. Use raw
completion mode with no chat template for the tax measurements (a template adds the same overhead
in every language; record it whenever one is used).

### 8.4 Metrics

| Metric | Definition |
|---|---|
| Token parity `rho_L` | median over items of `tok_L(i) / tok_en(i)`, plus mean and bootstrap 95% CI |
| Per-answer cost (batch = 1) | TTFT, prefill ms, decode ms, total ms, each per EEW and as a ratio to English on the same items |
| KV bytes per answer | `(n_prompt + n_out) * 2 * n_layers * n_kv_heads * head_dim * bytes_per_elem` |
| Capacity | `floor(num_blocks / blocks_per_answer)` at a fixed KV budget, plus the measured maximum concurrent requests before the first preemption |
| Saturation throughput | answers/s and EEW/s for single-language workloads |
| Cost per 1,000 answers | `1000 * gpu_price_per_hour / 3600 / answers_per_s`; price, source and access date come from config |
| Online latency | TTFT, TPOT, **TPEW** = `(finish - first_token) / EEW_out`, end-to-end per EEW; p50/p95/p99 by language; queueing delay; preemptions per request |
| Fairness gap | `G_p = quantile_p(TPEW_L) / quantile_p(TPEW_en)` |
| Service fairness | per-client service in EEW/s; Jain's index `(sum x)^2 / (n * sum x^2)` over backlogged clients |
| Price of fairness | `1 - answers_per_s(CF-VTC) / answers_per_s(FCFS)` on the same workload |
| Speculation | `alpha`, `tau`, speed-up = decode time per EEW without / with speculation, by language |
| Quantization | change in NLL per EEW and in chrF, by language |

### 8.5 Statistics

At least 3 repeats per configuration with different workload seeds. Report medians with 95%
bootstrap intervals, resampling requests within runs and runs across repeats. Compare languages
on the same items (paired).

### 8.6 Benchmarks

`bench/tokenizer_tax.py` (CPU), `bench/offline.py` (isolated per-answer costs),
`bench/capacity.py`, `bench/online.py` (load sweep × policy), `bench/spec.py`, `bench/quant.py`,
`bench/vllm_crosscheck.py`. All write the schema in §9.

### 8.7 vLLM cross-check

Same models, dtype, GPU and items. Measure TTFT and decode per EEW and saturation throughput by
language. The conclusion holds if the **language ratios** agree with MiniServe's within a
tolerance fixed in advance (for example ±15%); absolute speeds will differ and are reported
separately.

## 9. Results folders and configs

```text
results/<experiment>/<YYYYMMDDTHHMMSSZ>/
  config.yaml     resolved configuration
  run.json        git commit + dirty flag, seed, Python/torch/CUDA versions, GPU name, driver,
                  dtype, attention backend, start/end time
  raw.jsonl       one line per request: ids, lang, client, token counts, EEW, timestamps,
                  preemptions, speculation stats — never text
  steps.jsonl     optional per-step trace (batch composition, step time) for simulator calibration
  summary.json    aggregates with confidence intervals
  figures/        generated plots
  log.txt
```

Runs are resumable: each experiment iterates over a work list and skips completed items.
Configs live in `configs/models/` (Hugging Face id, pinned revision, dtype), `configs/engine/`
and `configs/experiments/` (model, data, languages, workload, policies, repeats, GPU price
source).

## 10. Simulated backend

- Purpose: develop and sweep scheduling policies on a CPU laptop.
- Step-time model fitted by least squares on GPU traces (`steps.jsonl`):
  `t_step = a + b * prefill_tokens + c * decode_seqs + d * sum(decode_context_tokens)`.
  `scripts/calibrate_sim.py` fits and reports the error on held-out traces (target: mean absolute
  percentage error under 10%).
- The same Scheduler, policies and BlockManager run on both backends. Simulated results are
  always labelled "simulated", and every RQ3 conclusion is re-checked on a real GPU run.

## 11. Testing strategy

- **Unit (CPU):** RoPE (both variants) against `transformers`; RMSNorm; one decoder layer; full
  model logits against `transformers` on tiny random Llama and Qwen2 configs (float32,
  `atol = 1e-4`); BlockManager invariants under random operation sequences; slot mapping;
  reference paged attention against dense SDPA for prefill chunks, decodes and GQA; scheduler
  budgets, chunking and preemption (outputs unchanged after a preemption); VTC counters and lift;
  CF-VTC equals VTC-token when `kappa = 1`; forced decoding emits exactly the forced ids;
  speculative exactness; int8 error bounds; metric functions on toy data.
- **Integration (CPU):** engine greedy outputs equal `transformers.generate` greedy for 20 prompts
  on the tiny model, at batch sizes 1, 4 and 16 and chunk sizes 8 and 32.
- **GPU (`-m gpu`):** the same equivalence on Qwen2.5-0.5B in float16 (first token 100%; at least
  95% of sequences identical over 64 tokens; investigate every divergence), Triton against the
  reference, and memory sizing.
- **vLLM (`-m vllm`):** cross-check scripts, run in the vLLM environment.

## 12. Hardware and model matrix

| Where | Use |
|---|---|
| Windows laptop, CPU | development, unit tests, tokenizer study, simulator sweeps |
| T4 16 GB (Kaggle/Colab free) | float16 only. Fits Llama-3.2-1B, Qwen2.5-0.5B/1.5B, and a 3B target with a 0.5–1B draft |
| L4 24 GB (a few paid hours) | fallback if a model or vLLM fails on T4, and final cross-checks |

Serving models: Qwen2.5-0.5B/1.5B/3B-Instruct (open) and Llama-3.2-1B/3B (gated).
Tokenizer-only additions: Gemma 3, Sarvam-1, tiktoken `o200k_base`.

## 13. What is known and what MiniServe adds

| Topic | Already known | MiniServe adds |
|---|---|---|
| Token tax | Ahia et al., EMNLP 2023 (API cost, 22 languages); Petrov et al., NeurIPS 2023; Johny et al., arXiv 2611.13058, 2026 (Indic, 9 tokenizers, FLORES-200; explicitly no serving or GPU experiments) | costs inside a running server: TTFT, decode, KV memory, capacity, throughput; Llama 3 and Gemma 3 tokenizers, which that study excluded |
| Quantization across languages | Marchisio et al., Findings of EMNLP 2024 (8–103B models) | 1–3B models, Indian languages, NLL per EEW |
| Speculative decoding across languages | Yi et al., arXiv 2406.16758 (2024); Paudel et al., arXiv 2605.30580 (2026) | Indian languages, measured in the same engine as the other costs |
| Serving systems | Orca (OSDI 2022); vLLM / PagedAttention (SOSP 2023); Sarathi-Serve (OSDI 2024) | reimplemented for learning and measurement |
| Fair scheduling | VTC, Sheng et al., OSDI 2024 (token-level fairness between clients, adaptable cost function) | a tokenizer-aware cost (CF-VTC) and a multilingual fairness evaluation |

Before claiming CF-VTC or the serving-level measurement is new, run the novelty check in
`docs/ROADMAP.md` (before Phase 4 and again before the write-up) and adjust the wording to what
the search finds.
