# MiniServe — Roadmap

Twelve weeks of part-time work (about 12–15 hours a week), from **1 February to 25 April 2027**,
with one buffer week. Start only after the PathTrust-X submission. Each phase has a prompt in
`docs/PROMPTS.md` (P-numbers below) and acceptance criteria that must pass before moving on.

## Milestones

| Milestone | Date | What exists |
|---|---|---|
| **M1 — Correct engine** | 28 Feb | Engine matches `transformers` outputs; English baseline against HF generate and vLLM |
| **M2 — The tax, measured** | 14 Mar | RQ1 headline numbers with confidence intervals, cross-checked in vLLM |
| **M3 — Compounding** | 28 Mar | Speculative decoding and quantization results by language |
| **M4 — Fair scheduler** | 11 Apr | CF-VTC against FCFS, SJF and VTC-token, simulated and validated on GPU |
| **M5 — Public release** | 25 Apr | README, write-up, figures, blog post; every number traceable to a run |

If you only reach **M2**, you already have a strong project (about 7.5/10). M3 takes it to about
8.5, and M4 + M5 to about 9.

## Optional early start (January, laptop only)

**Tokenizer study (P5)** needs no GPU and no engine. If you have a free weekend after 4 January,
run it early: it produces the `kappa` calibration file that CF-VTC needs later.

## Phase 0 — Setup (Week 1: 1–7 Feb) · P0

- `pyproject.toml` (src layout, extras `dev`, `bench`, `gpu`), ruff, pytest markers, CPU CI.
- Config dataclasses and YAML loading; run-folder utility (`results/<exp>/<run_id>/` with
  `run.json`); tiny-model test fixtures; `docs/DECISIONS.md` and `docs/notes/`.

**Accept when:** clean clone → `pip install -e ".[dev,bench]"` → tests and ruff pass on Windows
CPU; a dummy run writes a complete run folder.

## Phase 1 — Correct engine (Weeks 1–4: 1–28 Feb)

### 1A · Model layer · P1
Llama-architecture decoder covering Llama 3.x and Qwen2/2.5, RoPE (default and `llama3`),
safetensors loading, registry.
**Accept when:** logits match `transformers` on tiny random Llama and Qwen2 configs
(float32, atol 1e-4) for prompts of several lengths.

### 1B · KV cache and attention · P2
BlockManager, cache engine, slot mapping, reference paged attention.
**Accept when:** block-manager invariants hold under random operation sequences; paged attention
equals dense SDPA for prefill chunks, decodes and GQA.

### 1C · Scheduler core and engine · P3
Request lifecycle, FCFS policy, token budget, chunked prefill, preemption by recompute, sampler
with greedy and forced decoding, `LLMEngine`.
**Accept when:** greedy outputs equal `transformers.generate` for 20 prompts at batch sizes
1/4/16 and chunk sizes 8/32 on CPU; outputs are unchanged when preemption is forced; forced
decoding emits exactly the forced ids.

### 1D · Benchmark harness and GPU baseline · P4
`bench/` skeleton (data loaders, EEW, workloads, offline and online runners, metrics, report),
`scripts/gpu_run.py`, Kaggle/Colab notebook, vLLM environment instructions.
**Accept when:** on a T4, Qwen2.5-0.5B float16 passes the GPU equivalence test, and an English
throughput/latency comparison against HF generate and vLLM exists as a results run.

**→ M1 (28 Feb).** Write `docs/notes/phase-1.md`.

## Phase 2 — Measure the serving-level tax (Weeks 5–6: 1–14 Mar)

### 2A · Tokenizer study (CPU) · P5
Parity ratios for 13 languages × tokenizers (Qwen2.5, Llama 3, Gemma 3, Sarvam-1, `o200k_base`),
bootstrap CIs, `kappa` calibration file.

### 2B · Serving costs · P6
Offline per-answer costs, capacity at a fixed KV budget, single-language saturation throughput,
cost per 1,000 answers, for English, Hindi, Bengali, Tamil and Telugu on two MiniServe models;
vLLM cross-check.
**Accept when:** every headline ratio has a 95% CI from at least 3 repeats, and vLLM agrees on the
language ratios within the tolerance fixed beforehand (default ±15%), or the disagreement is
explained.

**→ M2 (14 Mar).** Draft the RQ1 section of the write-up now, while it is fresh.

## Phase 3 — Compounding effects (Weeks 7–8: 15–28 Mar)

### 3A · Speculative decoding by language · P7
Draft/target pairs, greedy verification, rollback, acceptance and speed-up per language on an
EN→X translation task.
**Accept when:** speculative greedy output equals non-speculative output exactly; `alpha`, `tau`
and speed-up reported per language with CIs.

### 3B · Quantization by language · P8
int8 weight-only implementation; int4 through a library; change in NLL per EEW and chrF by
language.
**Accept when:** int8 error bounds tested; quality changes reported per language with paired CIs.

**→ M3 (28 Mar).**

## Novelty check (do it twice: before Phase 4 and before the write-up)

Search arXiv, Google Scholar and the ACL Anthology for: *language fairness LLM serving*,
*multilingual fair scheduling inference*, *token tax serving latency*, *tokenizer-aware
scheduling*, and papers citing VTC (Sheng et al., 2024) and Johny et al. (2026). Record what you
find in `docs/DECISIONS.md`. Adjust claims: say "to our knowledge" only after this search, and
narrow the claim if something close exists.

## Phase 4 — The scheduler twist (Weeks 9–10: 29 Mar – 11 Apr)

### 4A · Policies and simulator · P9
SJF-tokens, VTC-token and CF-VTC policies; simulated backend calibrated from GPU traces; workloads
(balanced EN/HI backlog, Hindi minority 20%, bursty Hindi, four languages); fairness metrics.
**Accept when:** CF-VTC equals VTC-token when `kappa = 1`; simulator error on held-out traces is
under 10% (or reported); results for all policies × workloads × 3 seeds.

### 4B · GPU validation · P10
Re-run the key simulated comparisons on a real GPU.
**Accept when:** the direction and rough size of the fairness gap and of its reduction match the
simulator, or the difference is explained.

**→ M4 (11 Apr).** Headline: the fairness gap at p95 under FCFS and VTC-token, how much CF-VTC
closes it, and the price of fairness in answers per second.

## Phase 5 — Optional RQ4 (Week 11: 12–18 Apr) · P11

Hindi-specialised draft model by distillation from the target's outputs; does it recover the
speculative speed-up? Skip this if anything earlier slipped.

## Phase 6 — Clean write-up and release (Week 12: 19–25 Apr) · P12

- `docs/WRITEUP.md` from `docs/WRITEUP_TEMPLATE.md`, filled only from results runs.
- README: one-paragraph pitch, headline figure, three numbers, reproduce commands, limitations.
- `docs/RESULTS.md` generated by `bench/report.py`.
- A blog post (same content, friendlier), and a 2-minute demo script for interviews.
- Second novelty check, then decide whether to turn it into a workshop paper.

**→ M5 (25 Apr).** Buffer week: 26 April – 2 May.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| No reliable GPU | Kaggle/Colab free T4 for everything up to 3B; budget a few paid L4 hours for vLLM issues and final checks; simulator for scheduler sweeps |
| A model or vLLM fails on T4 (float16, older kernels) | Test the exact model in week 4; switch model or GPU early, not in week 10 |
| Kaggle/Colab sessions time out | Resumable runs that write incrementally (ARCHITECTURE §9) |
| Scope creep | One phase at a time; ideas go to `docs/DECISIONS.md`; M2 is a complete project on its own |
| Noisy timings | Warm-up, CUDA events, 3+ repeats, paired comparisons, same GPU type for every comparison |
| Overlap with new papers | Novelty check twice; position against Johny et al. (2026) and VTC explicitly |
| Code you can't explain | `docs/notes/phase-<n>.md` and the quiz prompt after every phase |
| Invented numbers | Golden rule 2 in `CLAUDE.md`; every number cites a run ID |
| Dataset terms | Never commit text; FLORES+ stays in git-ignored `data/` |

## CV lines (fill only from results)

> **MiniServe** — LLM inference engine (paged KV cache, chunked-prefill continuous batching,
> speculative decoding) reaching `{X}`% of vLLM's throughput. Measured the serving-level cost of
> Indian languages: Hindi needs `{Y}`× the GPU time per answer and fits `{Z}`% fewer concurrent
> answers than English. A content-fair scheduler cut the p95 latency gap from `{A}`× to `{B}`× at
> a `{C}`% throughput cost.

Short recruiter version:

> Built an AI serving engine and showed Hindi users pay `{Y}`× more per answer; my scheduler cut
> their extra wait from `{A}`× to `{B}`×.

## Interview kit (build during Phase 6)

- A 2-minute live demo: the same paragraph in English and Hindi → tokens, TTFT, KV blocks; then a
  simulated burst under FCFS and CF-VTC with the latency-per-word gap printed.
- `docs/notes/` explainers and the decisions log, re-read before each interview.
- One slide: architecture diagram, three numbers, one figure.
