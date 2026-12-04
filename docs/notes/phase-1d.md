# Phase 1D (P4a) — Benchmark harness: how it works

GPU runs (engine equivalence on Qwen2.5-0.5B, HF and vLLM baselines, the M1 numbers) are P4b;
`docs/notes/phase-1.md` will summarise M1 once those runs exist.

## Files (`src/miniserve/bench/`)

| File | Role |
|---|---|
| `data.py` | FLORES+ and IndicGenBench FLORES-IN loaders at pinned revisions into `data/`; IN22-Gen deferred |
| `units.py` | EEW (English whitespace words), native words, characters |
| `workloads.py` | documents (p + q sentences), `WorkItem`s, Poisson online workloads with clients |
| `schema.py` | allow-listed raw.jsonl fields; id-like strings only (no text in results) |
| `records.py` | finished `Request` -> raw.jsonl row; `TaggedWriter` for the step trace |
| `offline.py` | latency (batch 1) and throughput (all at once) modes, warm-up, repeats, resume |
| `online.py` | real-time arrival loop |
| `summary.py` | summary.json: medians with bootstrap CIs, paired ratios to English |
| `metrics.py` | every §8.4 metric as a pure function, plus the bootstraps |
| `report.py` | report.md tables and figures from a run folder |
| `experiment.py`, `run.py` | strict experiment config and the CLI |

Plus `scripts/gpu_run.py` (refuses to run without CUDA; zips the run folder),
`notebooks/gpu_runner.ipynb` (manual fallback) and `configs/experiments/m1_english_baseline.yaml`.

## The pipeline

```
config.yaml -> engine (model + KV pool) -> run folder (run.json: what actually runs)
            -> parallel items (all languages + English) -> documents (p prompt + q output sentences)
            -> per language: prompt ids, forced output ids, EEW from the English side
            -> offline / online runs -> raw.jsonl + steps.jsonl -> summary.json -> report.md
```

### Why documents and forced decoding make languages comparable

The same document (same aligned sentences) is served in every language. The prompt is the
first `p` sentences, and the model is **forced** to emit the next `q` sentences in that
language. So the *content* is identical; only the number of tokens differs. Dividing any cost
by EEW (the English word count of the same sentences) gives cost per unit of content, comparable
across languages. Paired ratios compare each language with English **on the same documents**,
which removes document-to-document variation from the comparison.

### Latency vs throughput mode

- **Latency (batch 1):** one request at a time, so TTFT, prefill and decode reflect only that
  request's token counts, with no batching effects. This is the per-answer cost of RQ1.
- **Throughput (all at once):** every request of one language is submitted together and the
  scheduler packs them. Answers/s and EEW/s over wall time give saturation throughput, which
  feeds cost per 1,000 answers.

### Statistics

At least 3 repeats (enforced by the config). Latency CIs use a **hierarchical bootstrap**: resample
repeats, then requests within each chosen repeat, so both run-to-run noise (GPU clocks,
background load) and request variation widen the interval. Throughput has one value per repeat,
so its CI resamples those values; with 3 repeats that interval is coarse, and that is reported as is.

### Keeping text out of results

Rule 3 is enforced by construction: raw.jsonl fields are allow-listed, and any string must be
id-like (no spaces, at most 80 characters). A sentence cannot pass. A test also scans every
file of a run folder for the dataset sentences.

## Likely interview questions

1. **What is EEW and why divide by it?** The English word count of the same aligned content.
   Content is identical across languages, so cost per EEW compares languages fairly; cost per
   token would hide exactly the tax being measured.
2. **Why forced decoding instead of free generation for the tax?** Free generation produces
   different content (and lengths) per language. Forcing the reference continuation fixes the
   content, so differences come only from tokenization.
3. **Why paired ratios?** Some documents are longer than others. Comparing Hindi and English on
   the same document cancels that variation, which gives much tighter intervals than comparing
   two unpaired distributions.
4. **What is a hierarchical bootstrap?** Resampling at two levels (repeats, then requests) so
   the CI reflects both sources of noise; a flat bootstrap over all requests would be too narrow.
5. **Why batch 1 for per-answer latency?** In a batch, a request's time depends on its
   neighbours. Batch 1 isolates the cost caused by the request's own token counts.
6. **How do you stop dataset text leaking into results?** An allow-listed schema with id-like
   strings, validated on every write, plus a test scanning the run folder for the sentences.
7. **How is a run resumable after a Kaggle timeout?** The output file is the checkpoint: latency
   skips recorded work ids; throughput and online batches are written only when complete, so a
   half-done batch is simply rerun.
8. **Why synchronize CUDA at the end of each step?** GPU kernels run asynchronously; without a
   sync, the clock would be read before the work finished and times would be too small.
9. **Why use IndicGenBench FLORES-IN for M1?** It is open, so jobs need no token; it has no article
   ids, so documents are consecutive sentences, which is recorded in run.json.
10. **What does `gpu_run.py` do if there is no GPU?** It exits with an error. A GPU experiment
    never silently runs on CPU (golden rule 4).

## M1 results (2026-12-03/04)

The batch-size sweep against HF generate and vLLM on a T4 is written up in
`docs/notes/m1-batch-sweep.md` (runs `20261203T221920Z`, `20261203T231034Z`,
`20261203T235448Z` under `results/m1_batch_sweep/`), with the GPU equivalence results it
depends on (`results/gpu_equivalence/20261203T190417Z` float32, `20261203T190240Z` float16).
