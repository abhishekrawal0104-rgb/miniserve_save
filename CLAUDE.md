# CLAUDE.md — MiniServe

Read this file at the start of every session. Detailed design is in `docs/ARCHITECTURE.md`,
the plan in `docs/ROADMAP.md`, and the per-phase prompts in `docs/PROMPTS.md`.

## What this project is

MiniServe is a small LLM inference engine (paged KV cache, continuous batching with chunked
prefill, speculative decoding, weight quantization) built to answer one question:

**What does it cost to *serve* Indian languages compared with English, and can serving-level
changes make that cost fairer?**

Prior work measured the "token tax" at the tokenizer and API-price level only. MiniServe measures
it inside a running server, where the costs compound, and tests a fix in the scheduler.

## Research questions

- **RQ1 — Serving-level token tax.** For identical content, how much more does serving an Indian
  language cost than English: tokens, time to first token, decode time, KV-cache memory, answers
  that fit per GPU, and cost per 1,000 answers? Across models with different tokenizers.
- **RQ2 — Compounding.** Do standard optimisations help Indian languages less than English?
  (a) speculative decoding acceptance and speed-up, (b) int8/int4 weight quantization quality.
- **RQ3 — Fair scheduling (the twist).** Under load, do FCFS and token-fair scheduling give
  Indian-language users worse latency per unit of content? Does a content-fair scheduler
  (CF-VTC: the Virtual Token Counter with a tokenizer-aware cost function) close the gap, and at
  what throughput cost?
- **RQ4 — Optional.** Does a Hindi-specialised draft model recover the speculative speed-up?

Do not change a research question, a metric definition or a fairness definition without asking.

## Golden rules

1. **Correctness before speed.** A feature is done only when its correctness test passes. The
   engine must match Hugging Face `transformers` outputs before any performance work.
2. **Never invent, estimate or round up numbers.** Every number that appears in docs, README,
   write-up or CV text must come from a file under `results/` and cite its run ID. If a result is
   missing, write `TODO(run needed)`, never a plausible value.
3. **Never commit dataset text.** FLORES+ is gated with terms that forbid re-hosting it where
   crawlers can reach it. `results/` and the repo may contain IDs, counts and metrics, never
   sentences. `data/` is git-ignored.
4. **No silent fallbacks.** If Triton, CUDA, a kernel or vLLM is unavailable, either fail with a
   clear error or record the backend actually used in `run.json`. Never quietly measure a
   different configuration from the one requested.
5. **One phase at a time.** Implement only what the current prompt asks. Put extra ideas in the
   "Ideas" section of `docs/DECISIONS.md` instead of building them.
6. **Ask the human first** before: downloading anything over 2 GB, using paid compute, adding a
   dependency that pins `torch`, deleting or overwriting results, or making a claim of novelty.
7. **Explain as you go.** The human must be able to explain every line in interviews. After each
   phase, write `docs/notes/phase-<n>.md`: how the code works, the key design choices and their
   trade-offs, and 8–10 likely interview questions with short answers.
8. **Log decisions.** Append every non-obvious design choice to `docs/DECISIONS.md`
   (date, decision, alternatives considered, reason).

## Environment

- **Development:** Windows laptop, CPU only. All unit tests must run on CPU in under about two
  minutes: `pytest -m "not gpu and not slow"`. Tests use tiny randomly initialised models built
  in the test itself, so they need no downloads.
- **GPU runs:** Kaggle or Colab notebooks (Linux) that clone the repo and run
  `scripts/gpu_run.py`. Sessions are time-limited, so every experiment must be resumable and
  write results incrementally.
- **T4 GPUs** have no bfloat16: run in float16, check for NaN/inf in logits, and record the dtype.
  Avoid P100 (too old for vLLM and no fp16 tensor cores).
- **Triton kernels** are Linux + CUDA only and optional. The PyTorch reference path must always
  work. Guard imports and record the attention backend in `run.json`.
- **vLLM** goes in a separate virtual environment because it pins its own `torch`. Only
  `bench/vllm_crosscheck.py` imports it.
- Gated models and datasets (Llama 3.2, Gemma 3, FLORES+, IN22) need the human's Hugging Face
  token and accepted terms. Read the token from the `HF_TOKEN` environment variable only.

## Commands

```text
pip install -e ".[dev,bench]"                    # CPU dev install
pytest -m "not gpu and not slow"                 # fast CPU tests
pytest -m gpu                                    # on a GPU machine
ruff check src tests scripts
python -m miniserve.bench.run --config configs/experiments/<name>.yaml
python -m miniserve.bench.report results/<experiment>/<run_id>
python scripts/gpu_run.py --config configs/experiments/<name>.yaml   # inside Kaggle/Colab
```

## Layout

```text
src/miniserve/
  config.py            EngineConfig, SchedulerConfig, SpecConfig, QuantConfig
  models/              Llama-architecture decoder (Llama 3.x, Qwen2/2.5), weight loading, registry
  kv_cache/            block_manager.py (block tables, free list), cache_engine.py (GPU KV pool)
  attention/           reference.py (PyTorch paged attention), triton_decode.py (optional)
  scheduler/           request.py, scheduler.py (budgets, chunked prefill, preemption), policies.py
  sampling.py          greedy, temperature/top-p, forced decoding
  spec_decode/         draft proposer, target verification, KV rollback, acceptance stats
  quant/               int8 weight-only linear; adapters for library int4
  engine.py            LLMEngine: add_request(), step(), run()
  model_runner.py      flattens a scheduled batch into tensors and runs the model
  sim/                 simulated backend: calibrated step-time model for fast scheduler sweeps
  bench/               data loaders, workloads, offline/online benchmarks, metrics, report
configs/               engine, model and experiment YAML
scripts/               gpu_run.py, calibration and plotting helpers
tests/                 unit and integration tests (markers: gpu, slow, vllm)
results/               one folder per run (see ARCHITECTURE §9); raw text never stored
docs/                  ARCHITECTURE, ROADMAP, PROMPTS, DECISIONS, RESULTS, WRITEUP, notes/
```

## Conventions

- Python 3.11+, type hints everywhere, `dataclasses` for records, `logging` (no print in `src/`).
- Ruff with line length 100. Keep functions short and named for what they compute.
- Seeds are set and recorded for every run. Configs are YAML; the resolved config is saved per run.
- Units: time in milliseconds, memory in bytes (display MiB/GiB). **EEW = English-equivalent word**,
  the content unit for all cross-language normalisation (ARCHITECTURE §8).
- GPU timing uses CUDA events or `torch.cuda.synchronize()` around timed regions, after warm-up.
- Every benchmark repeats at least 3 times and reports the median with a 95% bootstrap interval.

## Definition of done (every task)

- New code has tests; `pytest -m "not gpu and not slow"` and `ruff check` pass.
- GPU-only behaviour has `@pytest.mark.gpu` tests that the human can run on Kaggle or Colab.
- Any performance or cost statement is backed by a results run, cited by run ID.
- `docs/DECISIONS.md` updated if a design choice was made; `docs/notes/phase-<n>.md` at phase end.

## How to report back

End every task with: what changed (files), test results (counts, not "all good"), any result
numbers with their run IDs, open questions, and the exact command the human should run next.
If something failed or was skipped, say so first.
