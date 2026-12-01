# MiniServe — Prompts for Claude Code in VS Code

Copy each prompt into Claude Code exactly as written. `CLAUDE.md`, `docs/ARCHITECTURE.md` and
`docs/ROADMAP.md` carry the context, so the prompts stay short and every phase starts clean.

## How to use this file

1. Create an empty GitHub repo called `miniserve`, clone it, and copy in `CLAUDE.md` (repo root)
   and the `docs/` folder from this kit. Commit.
2. Open the folder in VS Code and open Claude Code.
3. **One phase per conversation.** Start a new conversation for each prompt. Claude Code reads
   `CLAUDE.md` automatically; the prompt points it to the right sections.
4. **Plan first.** Every prompt asks for a plan and tells Claude to wait. Read the plan, ask about
   anything unclear, then reply: `Approved. Implement it.` (Use plan mode if you prefer.)
5. **Verify yourself.** Run the test command from `CLAUDE.md` in your own terminal. Don't accept
   "done" without seeing the test counts.
6. **Learn it.** Read `docs/notes/phase-<n>.md`, then run the Quiz prompt (Q). Commit on a branch
   per phase and merge when the acceptance criteria in the roadmap pass.
7. **GPU steps.** Push, open the Kaggle or Colab notebook, run the cells Claude gives you,
   download the `results/` run folder, copy it into your repo, then continue the conversation.
8. If numbers look wrong use the Debug prompt (D); before moving on, use the Review prompt (R).

---

## P0 — Project setup (Week 1)

```text
Read CLAUDE.md and docs/ARCHITECTURE.md §9 and §11, and docs/ROADMAP.md "Phase 0".
First, confirm you understood the project by listing the golden rules in five short bullets.

Task: set up the repository skeleton for MiniServe.
- pyproject.toml with a src layout (package `miniserve`), Python >= 3.11, extras:
  dev (pytest, pytest-cov, ruff, hypothesis), bench (datasets, pandas, matplotlib, pyyaml,
  sacrebleu, tiktoken, huggingface_hub, safetensors, transformers), gpu (triton; Linux only).
  torch is a core dependency; do not pin a CUDA build.
- Ruff config (line length 100), pytest markers gpu, slow, vllm; a GitHub Actions CPU workflow
  running ruff and `pytest -m "not gpu and not slow"`.
- src/miniserve/config.py: dataclasses EngineConfig, SchedulerConfig, SpecConfig, QuantConfig,
  plus YAML load/save with validation (unknown keys are errors).
- src/miniserve/utils/runs.py: create results/<experiment>/<UTC timestamp>/ with config.yaml and
  run.json (git commit and dirty flag, seed, Python/torch/CUDA versions, GPU name or "cpu",
  dtype, attention backend, start/end time); append-only JSONL writers; resume support
  (skip completed work items).
- tests/conftest.py fixtures that build tiny random LlamaConfig and Qwen2Config models with
  transformers (hidden 64, 2 layers, 4 heads, 2 KV heads, vocab 512), saved to a tmp dir.
- .gitignore for data/, .venv, caches; empty docs/DECISIONS.md (sections: Decisions, Ideas)
  and docs/notes/.

Acceptance: fresh clone → pip install -e ".[dev,bench]" → ruff and CPU tests pass on Windows;
a test creates a complete run folder.

Process: give me a plan (files, key functions, tests, open questions) and wait for approval.
Then implement test-first, run the tests, and report as CLAUDE.md describes.
```

---

## P1 — Model layer (Weeks 1–2)

```text
Read CLAUDE.md, docs/ARCHITECTURE.md §4 and §11, docs/ROADMAP.md "1A".

Task: implement the Llama-architecture decoder that covers Llama 3.x and Qwen2/2.5.
- src/miniserve/models/llama_like.py: embedding, RMSNorm, RoPE (default and the `llama3`
  scaling variant, computing inv_freq exactly as transformers does), grouped-query attention
  with q/k/v biases when the config has them (Qwen2), SwiGLU MLP, final norm, lm_head with
  weight tying when tie_word_embeddings is true.
- The forward pass runs on a flattened token-major batch:
  forward(input_ids[T], positions[T], attn_meta) -> hidden[T, H]; compute_logits(hidden_rows).
- Attention calls an AttentionBackend protocol. Implement only DenseCausalBackend now
  (per-sequence causal attention over the tokens in the batch, no cache); the paged backend
  comes in P2, so design the protocol and attn_meta to accept block tables later.
- src/miniserve/models/loader.py: load safetensors weights (huggingface_hub.snapshot_download
  with a pinned revision), explicit name mapping, dtype and device; clear errors on missing or
  unexpected keys.
- src/miniserve/models/registry.py: map config.architectures to the implementation; raise a
  clear error for unsupported architectures.

Tests (CPU, float32): RoPE both variants vs transformers; one decoder layer vs transformers;
full-model logits vs transformers on the tiny Llama and Qwen2 fixtures, for 3 prompt lengths and
a batch of 3 sequences of different lengths flattened together (atol 1e-4). Add a @gpu test that
loads Qwen/Qwen2.5-0.5B-Instruct in float16 and compares last-token logits with transformers.

Explain in docs/notes/phase-1a.md: RoPE and the llama3 scaling, GQA, why a flattened batch.

Process: plan first and wait for approval; then test-first; report per CLAUDE.md.
```

---

## P2 — Paged KV cache and attention (Week 2)

```text
Read CLAUDE.md, docs/ARCHITECTURE.md §5 and §11, docs/ROADMAP.md "1B".

Task: paged KV cache and the reference paged attention backend.
- src/miniserve/kv_cache/block_manager.py with the API in ARCHITECTURE §5.2 (can_allocate,
  allocate, append_slots, free, truncate, num_free_blocks, block_table) and a watermark.
- src/miniserve/kv_cache/cache_engine.py: per-layer K and V tensors
  [num_blocks, B, n_kv_heads, head_dim]; sizing from free memory (§5.3) or an explicit
  kv_budget_bytes; slot mapping (slot = block_id * B + offset); write_kv via scatter.
- src/miniserve/attention/reference.py: PagedReferenceBackend implementing §5.4 for prefill
  chunks, decodes and multi-token queries (needed later for speculative verification) in one
  code path. Build the attention metadata (query_start_loc, query_lens, context_lens,
  block_tables, slot_mapping) in a small dataclass.

Tests (CPU): block-manager invariants under random operation sequences (hypothesis);
truncate frees whole blocks only when they become empty; paged attention equals dense causal
attention on random tensors for: single prefill, prefill split into chunks of 3 sizes, decode
for 5 sequences of different lengths, GQA, and B in {1, 16}. Then run the model from P1 with the
paged backend and confirm logits equal the dense backend.

Explain in docs/notes/phase-1b.md: why paging (fragmentation), slot mapping, the cost of the
gather in the reference path and what a kernel would change.

Process: plan first and wait for approval; then test-first; report per CLAUDE.md.
```

---

## P3 — Scheduler core, engine and forced decoding (Week 3)

```text
Read CLAUDE.md, docs/ARCHITECTURE.md §3, §6.1–6.3, §7.1 and §11, docs/ROADMAP.md "1C".

Task: the continuous-batching engine with an FCFS policy.
- scheduler/request.py: the Request dataclass and states from ARCHITECTURE §3.
- scheduler/policies.py: the policy interface (§6.3) and FCFSPolicy only.
- scheduler/scheduler.py: the step algorithm in §6.2 (decodes first, token budget, chunked
  prefill, max_num_seqs, preemption by recompute choosing the policy's victim).
- model_runner.py: turn a SchedulerOutput into flattened tensors and attention metadata, run
  the model, return logits only for rows that need a next token.
- sampling.py: greedy; temperature/top-p with a seeded generator; forced decoding that records
  the log-prob of the forced token and appends it (§7.1).
- engine.py: LLMEngine.add_request(), step(), run_until_complete(); per-request timestamps
  through an injectable Clock (RealClock now; a SimClock will be added in P9), and an optional
  per-step trace (batch composition, step time) written to steps.jsonl.

Tests (CPU, tiny fixtures): greedy outputs equal transformers.generate greedy for 20 prompts at
batch sizes 1, 4, 16 and max_num_batched_tokens chosen so prompts are chunked (chunk sizes 8 and
32); forcing preemption with a tiny KV budget leaves outputs unchanged and increments
num_preemptions; forced decoding emits exactly the forced ids and returns their log-probs;
timestamps are monotonic; finished requests free all blocks.

Explain in docs/notes/phase-1c.md: iteration-level batching, stall-free chunked prefill, why
recompute instead of swap, and what each timestamp means.

Process: plan first and wait for approval; then test-first; report per CLAUDE.md.
```

---

## P4 — Benchmark harness, GPU runner and English baseline (Week 4)

```text
Read CLAUDE.md, docs/ARCHITECTURE.md §8, §9, §12, docs/ROADMAP.md "1D".

Task: measurement infrastructure and the first GPU baseline.
- bench/data.py: loaders for FLORES+ (openlanguagedata/flores_plus, gated), Google's
  IndicGenBench FLORES-IN and IN22-Gen into git-ignored data/, keyed by item id and language;
  HF token from the HF_TOKEN environment variable only. Never write text into results/.
- bench/units.py: EEW and the other content counts (§8.2); bench/workloads.py: document
  builder (§8.3), offline request lists, online workloads with Poisson arrivals, clients and a
  language mix, all seeded.
- bench/offline.py and bench/online.py: runners that write raw.jsonl, steps.jsonl and
  summary.json in the §9 schema; GPU timing with CUDA events after warm-up; 3+ repeats.
- bench/metrics.py: every metric in §8.4 and paired bootstrap CIs; bench/report.py: tables and
  figures from a run folder; bench/run.py: the CLI in CLAUDE.md that dispatches an experiment
  config to the right runner.
- bench/hf_baseline.py: the same English workload through transformers generate.
- bench/vllm_crosscheck.py plus requirements-vllm.txt and instructions for a separate env.
  Emulate forced decoding in vLLM by generating exactly n_out tokens (ignore_eos=True,
  max_tokens=n_out): decode cost depends on token count and context length, not on which tokens.
- scripts/gpu_run.py and notebooks/gpu_runner.ipynb for Kaggle/Colab: clone, install, log in
  with the HF_TOKEN secret, run a config, zip the run folder. Runs must resume after timeouts.
- configs/experiments/m1_english_baseline.yaml (Qwen2.5-0.5B-Instruct, float16, English).

Acceptance: CPU tests for metrics, workloads and the run schema; the @gpu equivalence test on
Qwen2.5-0.5B float16 (first token 100%, >= 95% of sequences identical over 64 tokens; list any
divergences); then give me the exact notebook cells to run the English baseline for MiniServe,
HF generate and vLLM on a T4. After I bring the run folders back, write the M1 summary with run
IDs and update docs/notes/phase-1.md.

Process: plan first and wait for approval; then implement; report per CLAUDE.md.
```

---

## P5 — Tokenizer study, CPU only (can run in January)

```text
Read CLAUDE.md, docs/ARCHITECTURE.md §8.1–8.5 and §13, docs/ROADMAP.md "2A".

Task: the token-level tax on CPU, and the kappa calibration file for CF-VTC.
- Tokenizers (pin revisions; check each id exists and tell me which are gated):
  Qwen/Qwen2.5-1.5B-Instruct, meta-llama/Llama-3.2-1B, google/gemma-3-1b-it,
  sarvamai/sarvam-1, tiktoken o200k_base.
- Languages: the 13 in §8.1. Data: FLORES+ devtest (fall back to IndicGenBench FLORES-IN only if
  FLORES+ access fails, and record which was used).
- Per tokenizer × language: tokens per item, parity ratio rho_L (median, mean, paired bootstrap
  95% CI), tokens per EEW, characters and native words per item.
- Write configs/calibration/kappa.yaml: EEW per token for each (tokenizer, language), with the
  run ID it came from.
- Tables and figures via bench/report.py. Compare in a short note with Johny et al. 2026
  (arXiv 2611.13058), which covered 9 tokenizers but excluded Llama 3 and Gemma 3; flag any
  big disagreement on the tokenizers both studies share. Do not claim novelty for this part.

Acceptance: CPU-only run folder; numbers reproducible from the run; tests for the ratio and CI
functions on toy data.

Process: plan first and wait for approval; then implement; report per CLAUDE.md.
```

---

## P6 — Serving-level tax and vLLM cross-check (Weeks 5–6)

```text
Read CLAUDE.md, docs/ARCHITECTURE.md §5.3, §8 and §12, docs/ROADMAP.md "2B".

Task: measure RQ1 inside the engine.
- Languages: English, Hindi, Bengali, Tamil, Telugu. Models: Qwen2.5-1.5B-Instruct and
  Llama-3.2-1B (gated; if access fails, use Qwen2.5-0.5B-Instruct and tell me).
- Offline per-answer costs (batch 1, forced decoding, documents of p + q sentences — propose p and
  q from the token-length distribution): TTFT, prefill ms, decode ms, total, per EEW, and paired
  ratios to English.
- Capacity at a fixed kv_budget_bytes chosen so the constraint binds (propose a value and log
  the reason): theoretical answers per budget and the measured maximum concurrent requests before
  the first preemption.
- Single-language saturation throughput (answers/s, EEW/s) and cost per 1,000 answers using a GPU
  price I will put in configs/pricing.yaml with its source and date.
- vLLM cross-check on the same GPU and items. Fix the agreement tolerance for language ratios
  (default ±15%) in docs/DECISIONS.md BEFORE running it.
- Draft the RQ1 section of docs/WRITEUP.md (copied from docs/WRITEUP_TEMPLATE.md), filled only
  from these runs.

Give me the configs and notebook cells, estimate each run's time from earlier traces, and keep
every run resumable. After I return the run folders, produce the tables, figures and summary
with run IDs.

Process: plan first and wait for approval; then implement; report per CLAUDE.md.
```

---

## P7 — Speculative decoding by language (Week 7)

```text
Read CLAUDE.md, docs/ARCHITECTURE.md §5.2, §7.2, §8.4, docs/ROADMAP.md "3A".

Task: speculative decoding and its effect by language.
- spec_decode/: a draft engine with its own KV cache (same tokenizer as the target, checked at
  start-up), k-token greedy proposals, single-pass verification with query length k+1, greedy
  acceptance plus the correction/bonus token, rollback via BlockManager.truncate on both caches,
  per-request proposed/accepted counters. Scheduler reserves k+1 slots for verifying decodes.
- Pairs: Qwen2.5-0.5B-Instruct -> Qwen2.5-1.5B-Instruct (and -> 3B if it fits);
  Llama-3.2-1B -> Llama-3.2-3B if accessible.
- Task: free greedy generation on FLORES+ sentences: EN->X translation for Hindi, Bengali,
  Tamil and Telugu, plus HI->EN as the control whose output is English; k in {2, 4, 6}.
- Report alpha, tau and speed-up in decode time per EEW, by language, with CIs.

Tests: on CPU with two tiny random models sharing a vocabulary, speculative greedy output equals
non-speculative greedy output token for token for k in {1, 3, 5}, including a case where every
proposal is rejected; caches are consistent after rollback.

Process: plan first and wait for approval; then test-first; report per CLAUDE.md.
```

---

## P8 — Quantization by language (Week 8)

```text
Read CLAUDE.md, docs/ARCHITECTURE.md §7.3 and §8.4, docs/ROADMAP.md "3B".

Task: does quantization hurt Indian languages more?
- quant/int8_linear.py: symmetric per-output-channel int8 weight-only Linear, dequantised in
  the matmul; a function that swaps it into a loaded model. Record memory before and after.
- int4 for comparison through bitsandbytes NF4 via transformers, labelled "library int4".
- Quality per language (English, Hindi, Bengali, Tamil, Telugu): change in NLL per EEW on forced
  reference continuations (fp16 vs int8 vs int4, paired by item), and chrF (sacrebleu) on a small
  EN->X translation subset.

Tests: int8 reconstruction error bound per channel; a tiny model with int8 Linear stays within
a tolerance of the float model's logits.

Process: plan first and wait for approval; then test-first; report per CLAUDE.md.
```

---

## P9 — The scheduler twist: policies, simulator and workloads (Week 9)

```text
Read CLAUDE.md, docs/ARCHITECTURE.md §6 and §10, §8.4, docs/ROADMAP.md "Novelty check" and "4A".

Step 1 — novelty check. Search for the terms listed in the roadmap and for papers citing
Sheng et al. 2024 (VTC) and Johny et al. 2026. If you cannot search the web, say so and I will do
it. Log findings in docs/DECISIONS.md and tell me if anything changes our claims. Stop and wait.

Step 2 — after I confirm, implement:
- policies.py: SJFTokensPolicy, VTCTokenPolicy and CFVTCPolicy (§6.4). Follow the VTC paper's
  Algorithm 2 (arXiv 2401.00588) exactly for selection and the counter lift; cite it in the code.
  CF-VTC reads kappa from configs/calibration/kappa.yaml. w_in and w_out are configurable;
  justify defaults in docs/DECISIONS.md.
- sim/: SimClock and a SimModelRunner whose step time comes from the model in §10;
  scripts/calibrate_sim.py fits it on steps.jsonl from P6 runs and reports held-out error.
- Workloads: balanced EN/HI backlog; Hindi minority (20%); bursty Hindi; four languages
  (EN/HI/TA/BN). Clients are users with a language (for example 10 + 10).
- Metrics: TPEW by language (p50/p95/p99), fairness gap G_p, per-client service in EEW/s,
  Jain's index, price of fairness. Experiments: all policies x workloads x 3 seeds, simulated.

Tests: CF-VTC equals VTC-token when kappa = 1; counter lift prevents banking credit while idle;
no backlogged client starves over a long run; the scheduler stays work-conserving; simulated
and real backends produce the same scheduling decisions for the same step times.

Process: after step 1, plan and wait for approval; then test-first; report per CLAUDE.md.
```

---

## P10 — GPU validation of the scheduler (Week 10)

```text
Read CLAUDE.md, docs/ARCHITECTURE.md §6.4 and §10, docs/ROADMAP.md "4B", and the P9 results.

Task: confirm the simulated RQ3 findings on a real GPU.
- Pick the two most informative workloads from P9 and run FCFS, SJF-tokens, VTC-token and
  CF-VTC on a T4 with Qwen2.5-1.5B-Instruct, 3 seeds each. Keep total GPU time within what I can
  get (ask me), and make runs resumable.
- Compare measured fairness gaps, Jain's index and price of fairness with the simulator's
  predictions; explain any differences.
- Fill the RQ3 section of docs/WRITEUP.md, labelling simulated vs measured numbers.

Process: plan first and wait for approval; then implement; report per CLAUDE.md.
```

---

## P11 — Optional: Hindi draft model (Week 11)

```text
Read CLAUDE.md, docs/ARCHITECTURE.md §7.2, docs/ROADMAP.md "Phase 5", and the P7 results.

Task: can a Hindi-specialised draft model recover the speculative speed-up?
- Generate target (Qwen2.5-1.5B-Instruct) outputs for Hindi prompts from a split that does not
  overlap the evaluation items; fine-tune Qwen2.5-0.5B-Instruct on them with LoRA (peft) on a T4.
- Re-run the P7 evaluation for Hindi and English with the original and distilled drafts; check
  English acceptance does not collapse.
- Compare with Yi et al. 2024 and Paudel et al. 2026 in a short note; do not claim the method is
  new.

Process: plan first (including the GPU time estimate) and wait for approval; then implement.
```

---

## P12 — Clean write-up and release (Week 12)

```text
Read CLAUDE.md, docs/ROADMAP.md "Phase 6", docs/WRITEUP_TEMPLATE.md, and every summary.json
under results/.

Task: make the project presentable without changing any result.
- Complete docs/WRITEUP.md from the template. Every number must cite its run ID; anything
  missing becomes TODO(run needed). Add the run-ID table and the limitations section.
- Regenerate docs/RESULTS.md and all figures with bench/report.py; consistent styling, labelled
  axes with units, "simulated" labels where relevant.
- Rewrite README.md: one-paragraph pitch, headline figure, three numbers with CIs, quick start,
  reproduce commands, limitations, references.
- docs/BLOG.md: the same story for a general technical reader (about 1,200 words).
- scripts/demo.py: the 2-minute interview demo from the roadmap.
- Run the second novelty check and update the claims.
- Final audit: list every number in README, WRITEUP and BLOG with its source run, and flag any
  number without one.

Process: plan first and wait for approval; then implement; report per CLAUDE.md.
```

---

## Utility prompts

### R — Review before moving on

```text
Review phase <n> against docs/ROADMAP.md's acceptance criteria and the rules in CLAUDE.md.
Look especially for: timing without CUDA synchronisation or warm-up; comparing different items
across languages; unit mistakes (tokens vs EEW, ms vs s); silent fallbacks; text written into
results/; untested branches; results not traceable to a run ID. Do not edit code. Give me a list
ranked by severity with file:line and a proposed fix.
```

### Q — Quiz me like an interviewer

```text
Quiz me on phase <n> like an ML systems interviewer. Ask one question at a time and wait for my
answer. Mix concepts (for example: why paged KV? what does chunked prefill fix? why can
token-fair scheduling be unfair across languages?) with questions about our code. After each
answer, correct me and point to the exact file and function. 10 questions, then summarise what
I should revise.
```

### D — Debug suspicious numbers

```text
These results look wrong: <paste the numbers and run ID>. Do not change any metric definition
to make them look right. First list hypotheses (measurement error, configuration, data, real
bug), design the smallest check for each, run the checks, and report what you found before
proposing a fix.
```

### S — Resume after a break

```text
Read CLAUDE.md, docs/ROADMAP.md, docs/DECISIONS.md and the newest files in docs/notes/ and
results/. Tell me where the project stands against each milestone's acceptance criteria, what
is unfinished, and the single next step. Do not change anything.
```

### G — Prepare a GPU run

```text
Prepare a GPU run for <experiment>. Check the config exists and is complete, estimate the
runtime from earlier steps.jsonl traces, confirm the run resumes after a timeout, and give me
the exact notebook cells for Kaggle or Colab, including how to download the run folder.
```
