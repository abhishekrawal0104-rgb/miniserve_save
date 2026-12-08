# MiniServe — Decisions log

Append every non-obvious design choice (CLAUDE.md, golden rule 8): date, decision,
alternatives considered, reason. Newest at the bottom.

## Decisions

### 2026-12-01 · P0 · One nested `EngineConfig`
- **Decision:** `SchedulerConfig`, `SpecConfig` and `QuantConfig` are nested fields of
  `EngineConfig`, so a single YAML file describes one engine instance.
- **Alternatives:** four sibling top-level configs passed separately.
- **Reason:** one resolved `config.yaml` per run is easier to diff and cite; a speculative setup
  later needs two engines, and each gets its own complete config.

### 2026-12-01 · P0 · Strict config validation
- **Decision:** unknown keys, wrong types (including `bool` where an `int` is expected) and
  out-of-range values raise `ConfigError` with the full dotted path. An `int` is accepted for a
  `float` field and stored as `float`. Validation also runs on direct construction
  (`__post_init__`).
- **Alternatives:** warn and ignore unknown keys; use pydantic.
- **Reason:** a typo must never silently measure the default (golden rule 4). Pydantic would be
  an extra dependency for about 60 lines of checking.

### 2026-12-01 · P0 · `max_num_batched_tokens >= max_num_seqs`
- **Decision:** validation requires the per-step token budget to be at least `max_num_seqs`.
- **Alternatives:** allow any budget and let the scheduler cap the number of decodes.
- **Reason:** decodes are scheduled first (ARCHITECTURE §6.2), one token per running sequence;
  a smaller budget could not even serve every running decode, which would starve requests.

### 2026-12-01 · P0 · `git_dirty` ignores untracked files
- **Decision:** `git status --porcelain --untracked-files=no`; outside a git repo, `git_commit`
  and `git_dirty` are `null` and `git_error` explains why.
- **Alternatives:** count untracked files; fail when git is unavailable.
- **Reason:** new `results/` folders are untracked, so counting them would mark almost every run
  as dirty. Recording the error instead of failing keeps zipped Kaggle copies usable without
  hiding the missing provenance.

### 2026-12-01 · P0 · Run IDs and resume
- **Decision:** the run ID is the UTC start time to the second (`YYYYMMDDTHHMMSSZ`, ARCHITECTURE
  §9). Creating a folder that already exists raises `RunError`. Resume reopens the same folder
  and appends the time to `run.json["resumes"]`. Work items are skipped by a key field read back
  from the JSONL output.
- **Alternatives:** add a random suffix to avoid collisions; keep a separate "done" file.
- **Reason:** the run ID stays exactly the documented format; overwriting results needs the
  human's approval (golden rule 6). The output itself is the record of done work, so it can
  never disagree with a separate checkpoint.

### 2026-12-01 · P0 · JSONL durability
- **Decision:** flush and `fsync` after every line; on reopen, a partial last line (no trailing
  newline) is moved to `<name>.corrupt` and logged. `run.json` is written via a temp file and
  `os.replace`.
- **Alternatives:** buffered writes; silently drop the partial line.
- **Reason:** Kaggle/Colab sessions are killed without warning. Per-line fsync is cheap at one
  line per request. Quarantining keeps evidence rather than silently discarding data.

### 2026-12-01 · P0 · Tiny test models
- **Decision:** the Llama fixture has untied embeddings; the Qwen2 fixture has tied embeddings
  (and q/k/v biases by default). Both are seeded (`torch.manual_seed(0)`) and saved as
  safetensors. The builder lives in `tests/tiny_models.py`; `conftest.py` only wraps it in
  session fixtures.
- **Alternatives:** tie both or neither; put the builder inside `conftest.py`.
- **Reason:** P1 must test both lm_head paths. Importing from `conftest.py` is a pytest
  anti-pattern.

### 2026-12-01 · P0 · CI installs CPU torch from the PyTorch index
- **Decision:** CI installs `torch` from `https://download.pytorch.org/whl/cpu` before installing
  the package. `torch` has no version or CUDA pin in `pyproject.toml`.
- **Alternatives:** default PyPI wheel; pin a `+cpu` version.
- **Reason:** the PyPI Linux wheel pulls several GB of CUDA libraries. Choosing the index selects
  a build, not a version.

### 2026-12-01 · P0 · Local Python 3.12 virtual environment
- **Decision:** develop in `.venv` created with Python 3.12 (the laptop's default `python` is
  3.10, below `requires-python >= 3.11`). CI uses 3.11, the minimum supported version.
- **Reason:** test the lower bound in CI and a current version locally.

### 2026-12-01 · P1 · `safetensors` and `huggingface_hub` are core dependencies
- **Decision:** moved from the `bench` extra to core dependencies. `transformers` stays in
  `bench` and is imported only by tests and benchmarks.
- **Alternatives:** keep them optional and import lazily.
- **Reason:** the engine cannot load weights without them. Neither pins `torch`. Approved by the
  human on 2026-12-01.

### 2026-12-01 · P1 · Parse `config.json` directly, both RoPE layouts
- **Decision:** `ModelArgs.from_hf_config` reads the raw dict. It accepts the old layout
  (top-level `rope_theta` + `rope_scaling`, used by the Hub checkpoints) and the new one
  (`rope_parameters`, written by `transformers` v5). It rejects with `UnsupportedModelError`:
  sliding-window attention, RoPE types other than `default`/`llama3`, `partial_rotary_factor
  != 1`, activations other than `silu`, and unknown architectures.
- **Alternatives:** build a `transformers` config object and read its attributes.
- **Reason:** keeps `transformers` out of the serving path, and makes every unsupported feature
  an explicit error instead of a silently different model.

### 2026-12-01 · P1 · Module names mirror Hugging Face; q/k/v and gate/up stay unfused
- **Decision:** `model.layers.{i}.self_attn.q_proj` etc. match checkpoint names, and the loader
  checks them against an explicit list (`expected_weight_shapes`).
- **Alternatives:** fused `qkv_proj` and `gate_up_proj` (as vLLM does), with a renaming map.
- **Reason:** readability and a trivially checkable mapping first. Fusion is a speed change for
  later (see Ideas).

### 2026-12-01 · P1 · RoPE frequencies are not a module buffer
- **Decision:** `inv_freq` is computed in float32 on CPU and kept as a plain attribute; cos/sin
  are computed in float32 and cast to the activation dtype, as transformers does.
- **Alternatives:** a non-persistent buffer.
- **Reason:** `model.to(float16)` casts buffers, which would round the frequencies. Building
  the model under the `meta` device must also still produce real frequencies.

### 2026-12-01 · P1 · Loader builds on `meta`, then loads strictly
- **Decision:** construct under `torch.device("meta")`, `to_empty` on the target device, cast,
  re-tie embeddings, then `load_state_dict(strict=True)`. Missing, unexpected and wrong-shape
  tensors are collected and raised together. Old `rotary_emb.inv_freq` tensors are ignored (logged).
  For tied configs an extra `lm_head.weight` is accepted only if it equals the embedding.
- **Alternatives:** random-init on the device and copy; `strict=False`.
- **Reason:** no wasted random init for 3B models, and no silently missing weights.

### 2026-12-01 · P1 · Dense backend repeats KV heads with `repeat_interleave`
- **Decision:** grouped-query attention expands each KV head to `num_heads / num_kv_heads`
  consecutive query heads, like transformers' `repeat_kv`.
- **Alternatives:** SDPA's `enable_gqa=True`.
- **Reason:** explicit and identical to the reference. A deliberate swap to `.repeat` (wrong
  head pairing) made 11 tests fail, so the tests do pin this down.

### 2026-12-01 · P1 · GPU float16 tolerance
- **Decision:** the @gpu test on Qwen2.5-0.5B-Instruct requires an identical last-token argmax,
  finite logits, and max |Δ logit| ≤ 0.1 against transformers (both float16, SDPA).
- **Alternatives:** relative tolerance; atol 1e-2.
- **Reason:** logits are of order ±20, and float16 accumulation differences of about 1e-2 are
  normal. Approved by the human on 2026-12-01. The float32 CPU tolerance stays at 1e-4.

### 2026-12-01 · P1 · Pinned revision for Qwen2.5-0.5B-Instruct
- **Decision:** `configs/models/qwen2.5-0.5b-instruct.yaml` pins commit
  `7ae557604adf67be50417f59c2c2f167def9a775` (Hub API, looked up 2026-12-01). Hub ids without a
  revision are rejected by `resolve_model_dir`.

### 2026-12-01 · Tooling · `scripts/kaggle_job.py` runs GPU jobs from the laptop
- **Decision:** a small CLI (approved by the human as "option A", outside the phase plan) that
  uploads `git archive HEAD` plus the commit hash as the private dataset `<user>/miniserve-code`,
  pushes a generated runner as a private Kaggle script kernel (GPU, internet, machine shape
  `NvidiaTeslaT4`), polls the status and downloads the outputs to the git-ignored `kaggle_runs/`.
- **Safety rules:** uncommitted changes to tracked files are refused, so each result maps to one
  commit. Only committed files are uploaded, so git-ignored `data/` never leaves the laptop. The
  runner checks the GPU name and records `gpu_mismatch` instead of running on another GPU
  (golden rule 4). It always exits 0 so Kaggle keeps the outputs; the real outcome and the
  command's exit code are in `job_info.json`, and `run`/`fetch` return non-zero unless the
  status is `finished`.
- **Alternatives:** clone a private GitHub repo inside the job (needs a GitHub token on Kaggle);
  run notebooks by hand (slow, error-prone).
- **Reason:** every GPU step until M5 needs this. Kaggle's own help (kaggle 2.2.5) says P100 is
  retired and the default GPU is the T4; the T4 is still requested explicitly and checked.
- **Known limits:** jobs wait in Kaggle's normal GPU queue and use the weekly quota. Gated models
  will need `HF_TOKEN` inside the job, which is not wired up yet (decide before P6). The
  `kaggle` extra lists `six` because kaggle 2.2.5 imports it without declaring it.

### 2026-12-01 · Tooling · Kaggle jobs run one at a time
- **Finding:** a kernel mounts the *latest* version of `<user>/miniserve-code` when it starts,
  not the version current at submission. Uploading new code while a job is queued would make
  that job run the newer commit (`job_info.json` would still record which commit ran, so it is
  detectable, not silent).
- **Decision:** submit Kaggle jobs one at a time until the tool pins dataset versions or uses
  one dataset per commit (see Ideas).

### 2026-12-01 · P2 · BlockManager keyed by request id, LIFO free list
- **Decision:** the §5.2 API takes a hashable request id (the `Request` class arrives in P3).
  The free list is a LIFO stack, so allocation is deterministic. Every operation is all or
  nothing: a failed `allocate`/`append_slots` changes nothing.
- **Alternatives:** take a `Request` object now; FIFO free list.
- **Reason:** keeps P2 independent of P3. Determinism makes failures reproducible.

### 2026-12-01 · P2 · Watermark applies to admissions only
- **Decision:** `can_allocate`/`allocate` keep `int(watermark * num_blocks)` blocks free;
  `append_slots` for a running request may use them.
- **Alternatives:** apply the watermark to every allocation.
- **Reason:** the reserve exists so running requests can grow without immediate preemption
  (vLLM does the same). Applying it to appends would preempt sooner, for no benefit.

### 2026-12-01 · P2 · Explicit bottom-right causal mask in the paged backend
- **Decision:** `PagedReferenceBackend` passes an explicit boolean mask
  (`key_pos <= context_len - query_len + i`) to SDPA instead of `is_causal=True`.
- **Alternatives:** `is_causal=True`.
- **Reason:** with fewer queries than keys (chunks, decodes, verification), SDPA's `is_causal`
  aligns the mask top-left, so a decode would see only key 0. Replacing the mask with
  `is_causal` on purpose made 21 tests fail, so this is pinned down.

### 2026-12-01 · P2 · `profile_num_blocks` subtracts the activation peak
- **Decision:** after loading weights, run one dense forward over `max_num_batched_tokens`
  tokens, measure the peak extra allocation, then
  `num_blocks = floor((free - activation_peak) * kv_fraction / bytes_per_block)`.
- **Alternatives:** use `mem_get_info()` free memory as is (ARCHITECTURE §5.3 wording).
- **Reason:** activations are freed after the dummy forward, so raw free memory would
  over-count and the first real large step could run out of memory. Not covered: the reference
  backend's per-sequence gather at long contexts, which needs extra memory beyond this
  estimate. Capacity experiments use the explicit `kv_budget_bytes` instead.

### 2026-12-01 · P2 · Block tables padded with 0
- **Decision:** `AttentionMetadata.for_paged` pads block tables to the longest one with 0.
  Entries past `ceil(context_len / B)` are never read.
- **Alternatives:** pad with -1.
- **Reason:** 0 is always a valid index, so an accidental read cannot crash the gather. The
  tests check outputs, so a wrong read would still be caught.

### 2026-12-01 · P3 · One bookkeeping rule for prefill, decode and recompute
- **Decision:** a request computes `all_token_ids[num_computed : num_computed + n]` each step;
  when `num_computed` reaches `num_tokens` the next token is sampled. Preemption sets
  `num_computed = 0` and keeps `output_ids`, so recompute is just a longer prefill.
- **Alternatives:** separate code paths for prefill, decode and recompute.
- **Reason:** one path means one set of tests. Breaking the reset on purpose made the
  preemption tests fail, so recompute correctness is pinned down.

### 2026-12-01 · P3 · Test grid for batch size × token budget
- **Decision:** greedy-equivalence tests use (max_num_seqs, max_num_batched_tokens) in
  {(1, 8), (1, 32), (4, 8), (4, 32), (16, 16), (16, 32)}, keeping the P0 rule
  `max_num_batched_tokens >= max_num_seqs`. Approved by the human on 2026-12-01.
- **Alternatives:** (16, 8) as PROMPTS.md lists it, which would need dropping the P0 rule.
- **Reason:** with 16 running decodes, a budget of 8 cannot serve one token each. Every
  combination still chunks prompts (lengths 1–40).

### 2026-12-01 · P3 · Preemption from continuing prefills, strict FCFS admission
- **Decision:** running prefill chunks may preempt the policy's victim, like decodes. Admission
  stops at the first waiting request that does not fit (no skipping ahead). Approved by the
  human on 2026-12-01.
- **Alternatives:** only decodes preempt; admit any request that fits.
- **Reason:** without the first, mid-prefill requests can deadlock a full pool. The second keeps
  FCFS a clean, vLLM-like baseline for RQ3.

### 2026-12-01 · P3 · Impossible requests are rejected at `add_request`
- **Decision:** reject if `prompt + max_new_tokens > max_model_len`; if
  `ceil((prompt + max_new_tokens - 1) / B) > num_blocks - watermark_blocks`; or, with chunked
  prefill off, if `prompt + max_new_tokens - 1 > max_num_batched_tokens` (a recompute must fit
  in one step).
- **Alternatives:** accept and fail later.
- **Reason:** such a request would preempt itself forever. `- 1` because the last sampled
  token is never fed back.

### 2026-12-01 · P3 · Timestamps and the step trace
- **Decision:** all timestamps in ms from an injectable clock. `arrival_ts` at `add_request`;
  `first_scheduled_ts` when first scheduled; `first_token_ts` and `finish_ts` at the end of the
  step that produced them, read after sampling (which copies tokens to the CPU and so waits for
  the GPU). `steps.jsonl` records per-step composition, including `decode_context_tokens` for
  the simulator's step-time model (§10).
- **Reason:** the end-of-step time is when a token is available to the user; the explicit
  clock lets P9's simulator replace real time.

### 2026-12-01 · P3 · Forced log-probs in float32 on the selected rows
- **Decision:** `log_softmax(logits.float())[forced_id]` for each forced step. Matches
  transformers teacher-forced log-probs within 1e-4 on the tiny models, including under
  preemption.

### 2026-12-01 · P4 · Split into P4a (CPU harness) and P4b (GPU runs)
- **Decision:** P4a builds and tests the whole harness on CPU. P4b adds the GPU engine
  equivalence test, the HF and vLLM baselines, and the M1 runs. Approved by the human.
- **Reason:** P4b depends on GPU queue time and a vLLM install; P4a does not.

### 2026-12-01 · P4 · M1 English baseline uses IndicGenBench FLORES-IN
- **Decision:** the English side of `google/IndicGenBench_flores_in` @ f865043829, split
  `test`. It is open (CC BY-SA 4.0), so the Kaggle job needs no token. FLORES+ (gated) comes in
  with P5/P6. Approved by the human.
- **Consequences:** IndicGenBench has no article ids, so documents are consecutive sentences in
  file order (`grouping: consecutive` in run.json). Item ids are file positions. The English
  side is required to be identical across language files (checked on load).

### 2026-12-01 · P4 · IN22-Gen loader deferred
- **Decision:** `load_parallel("in22_gen", ...)` raises NotImplementedError.
- **Reason:** the dataset is gated and its file layout could not be inspected without a token;
  writing a loader for a guessed format would be an untested fallback. Implement it once
  HF_TOKEN with accepted terms is available.

### 2026-12-01 · P4 · No text can reach results/
- **Decision:** `bench/schema.py` allow-lists every raw.jsonl field with its type. Every string
  in raw.jsonl and summary.json must be id-like (`[A-Za-z0-9_.:/+@=-]`, max 80 chars), so a
  sentence (which has spaces) is rejected. `RawWriter` validates before writing. The CLI test
  also scans every file of a run folder for the dataset sentences.
- **Reason:** golden rule 3, enforced by construction rather than by care.

### 2026-12-01 · P4 · Offline modes, resume units and CIs
- **Decision:** `latency` = batch 1 (one request at a time); `throughput` = per language, all
  requests at once. Warm-up requests are not recorded. Resume skips recorded work ids in
  latency mode. Throughput (repeat, language) batches and online repeats are written only at
  their end, so they are atomic. Latency CIs resample repeats, then requests within them;
  throughput CIs resample the per-repeat values; ratios to English are paired by document
  (each document's value is its median over repeats).
- **Reason:** §8.4–8.5; atomic batches avoid half-measured throughput after a timeout.

### 2026-12-01 · P4 · Timing on GPU
- **Decision:** `LLMEngine.step` calls `torch.cuda.synchronize()` before reading the clock at
  the end of each step on CUDA. Online arrivals use the scheduled arrival time as `arrival_ts`.
- **Reason:** timestamps must include the step's GPU work; queueing delay must not shrink when
  the loop is busy.

### 2026-12-01 · P4 · `repeats >= 3` enforced by the experiment config
- **Reason:** CLAUDE.md requires at least 3 repeats for every benchmark; making it a config
  error means it cannot be forgotten.

### 2026-12-01 · P4 · Larger engine-equivalence combinations marked `slow`
- **Decision:** the default CPU suite keeps (1, 8) and (16, 32) per model; the other four
  batch/budget combinations run with `-m slow` and in full runs. Approved by the human.
- **Reason:** keep `pytest -m "not gpu and not slow"` under about two minutes (68 s now).

### 2026-12-01 · P4b · Baselines emulate forced decoding by token count
- **Decision:** HF and vLLM generate exactly `n_out` greedy tokens (HF:
  `min_new_tokens = max_new_tokens = n_out`; vLLM: `min_tokens = max_tokens = n_out`,
  `ignore_eos`). MiniServe feeds the reference tokens.
- **Alternatives:** a hand-written forced loop around the HF model (exact tokens, but then it
  is no longer "HF generate"); free generation (different lengths per system).
- **Reason:** as PROMPTS.md says, decode cost depends on token count and context length, not
  on which tokens; all three systems do the same amount of work per request.

### 2026-12-01 · P4b · HF baseline: latency mode only, plain greedy, sdpa
- **Decision:** the config rejects `system: hf` with throughput or online modes. The checkpoint's
  generation defaults (Qwen sets sampling and repetition penalty 1.05) are replaced with plain
  greedy. TTFT comes from a streamer: `generate` calls `put` with the prompt, then once per
  token after copying it to the CPU, so the second call marks the first token.
- **Alternatives:** padded static batches for HF throughput (would measure padding waste
  and the longest request, not serving).
- **Reason:** HF `generate` is the "no serving system" reference for per-answer latency;
  continuous-batching throughput is compared against vLLM instead.

### 2026-12-01 · P4b · vLLM cross-check: 0.6.6.post1 in its own venv, MiniServe's settings
- **Decision:** `requirements-vllm.txt` pins `vllm==0.6.6.post1` (V0 engine, XFormers attention,
  which runs on T4 / sm75 in float16). `scripts/vllm_job.sh` builds the venv under `/tmp` and
  installs MiniServe with `--no-deps`. Block size, max_num_seqs, token budget, chunked prefill
  and memory fraction mirror the MiniServe config; everything else is vLLM's default
  (CUDA graphs on), recorded in run.json with the attention backend vLLM reports.
  Timing uses vLLM's per-request metrics; if they are missing the run fails.
- **Alternatives:** a newer V1 vLLM (weaker T4 support); `enforce_eager` to match MiniServe
  (hides a real vLLM advantage the cross-check should show).
- **Reason:** the cross-check is "how far is MiniServe from a production server on the same
  hardware and settings", so vLLM runs as users run it.

### 2026-12-01 · P4b · GPU equivalence test: one MiniServe batch vs HF one prompt at a time
- **Decision:** 32 prompts (24 English, 8 other: Hindi, Bengali, Tamil, code, arithmetic),
  64 greedy tokens with EOS ignored on both sides. MiniServe runs them all in one continuous
  batch; HF `generate` runs each alone. Every divergence is printed with its position and
  HF's logit gap between the two tokens.
- **Reason:** the batch exercises chunked prefill, paging and mixed batches, which is what M1
  measures. The logit gap separates float16 near-ties from real bugs.

### 2026-12-01 · P5 · IndicGenBench FLORES-IN files are shuffled per language
- **Finding:** every `flores_en_<xx>_test.json` holds the same 1,012 unique English sentences,
  but each file in its own order (0–3 positions agree with the en->hi file). Positional
  alignment, used until now, would have paired different sentences.
- **Decision:** join languages on the exact English sentence; the en->hi file's order defines
  the item ids (so P4a's English-only ids are unchanged), and it is always read. A file whose
  English set differs or repeats a sentence is an error.
- **Consequence for M1/P6:** "consecutive" documents built from IndicGenBench are probably not
  article-coherent (the en->hi order is likely shuffled too). Costs per EEW are unaffected
  (content is still identical across languages), but prompts are not natural paragraphs.
  Prefer FLORES+ (which has article URLs) for P6 once HF_TOKEN is set.

### 2026-12-01 · P5 · Tokenizer study design
- **Decision:** count tokens with `add_special_tokens=False` (tiktoken: `encode_ordinary`);
  download tokenizer files only. One pass, since counts are deterministic; CIs bootstrap
  items (2,000 resamples, seed 0). kappa = total EEW / total tokens (approved); the median of
  per-item EEW/token is stored next to it. Resume unit = (tokenizer, language); gated
  tokenizers are added later to the same run with `--resume`. FLORES+ -> IndicGenBench
  fallback happens only on an access error and is recorded in run.json.
- **Alternatives:** 3 identical repeats (no information); median-of-items kappa (lets short
  items dominate a quantity the scheduler applies to token totals).
- **Reason:** approved by the human on 2026-12-01.

### 2026-12-01 · P5 · All text is NFC-normalised after loading
- **Decision:** `load_parallel` applies Unicode NFC to every text after the alignment checks
  (config `normalization: NFC`, the default; `none` keeps the raw text). Recorded as
  `data_normalization` in run.json and kappa.yaml; a run refuses to resume with a different
  form. Approved by the human.
- **Why:** IndicGenBench stores many Bengali, Assamese and Punjabi letters in a non-NFC form;
  Sarvam-1 (SentencePiece) counts the forms differently, so un-normalised text measured the
  dataset's encoding, not the language (run 20261201T164253Z vs Johny et al., see
  docs/notes/p5-johny-comparison.md). Byte-level BPE counts were unaffected in a check.
- **Alternatives:** raw text (measures storage accidents); NFKC (also folds compatibility
  characters, which changes content, not just encoding).

### 2026-12-03 · P4b · float32 diagnostic for the engine-vs-HF test; acceptance bar unchanged
- **Context:** first T4 run (Kaggle job gpu-all, commit 9018d43, 2026-12-03): float16 first
  token 32/32, identical sequences 28/32 = 87.5% < 95%. Three of the four divergences had an
  HF logit gap of 0.0000 and one 0.0156 (log in the git-ignored kaggle_runs/gpu-all/).
- **Decision:** keep the float16 test and its bar as PROMPTS.md sets them. Add the same 32
  prompts in float32 with the same bar, and record our logits beside HF's (a test-only tap on
  the sampler). Both runs write `results/gpu_equivalence/<run_id>/divergences.json`: first
  divergent position, both systems' gaps there, max |logit difference| before it.
- **Alternatives:** count divergences with a gap <= one float16 step as matches (changes the
  acceptance definition: the human's call); look only at HF's gap (says nothing about how
  far our logits are from HF's).
- **Reason:** requested by the human on 2026-12-03. Float32 removes float16 near-ties, so
  divergences that remain there would point to a real bug.

### 2026-12-03 · Tooling · Kaggle runs record their commit and run from a writable copy
- **Finding:** in the gpu-all job Kaggle had unpacked the code archive itself, so the command
  ran inside read-only /kaggle/input (pytest could not write its cache; results/ would fail).
  Also, run.json had no commit there because `git archive` has no .git folder.
- **Decision:** the runner copies an unpacked archive to /tmp/miniserve before running.
  `git_info` falls back to the archive's MINISERVE_COMMIT file (clean by construction: the
  upload refuses uncommitted changes) and records `git_commit_source` ("git" or that file).
- **Alternatives:** write results to /kaggle/working directly (every runner would need a path
  flag); leave the commit null (results without provenance).

### 2026-12-03 · P4b · Batch-size sweep: waves of B, peak KV in use, per-request decode speed
- **Decision (approved by the human on 2026-12-03):** workload mode `batch` with
  `batch_sizes` (M1: 1, 4, 16, 64; configs `m1_batch_sweep{,_hf,_vllm}.yaml`, 192 English
  documents so every B divides them). Each language's documents go in waves of B, submitted at
  one instant; the next wave starts when the last request of the previous one finishes. One
  untimed warm-up wave per B. Same model, data, forced lengths, greedy, scheduler settings and
  repeats (3) for MiniServe, HF and vLLM.
  - HF: one left-padded `generate` per wave, running to the wave's longest output (static
    batching); a request finishes at the step that produced its own last token.
  - Metrics: TTFT; decode tokens/s per request = (n_out - 1) / decode time (also added to
    latency mode); per repeat, output tokens/s, answers/s, EEW/s = totals / summed wave times.
  - Peak KV bytes in use per wave: MiniServe and vLLM = most blocks allocated right after a
    scheduling decision x bytes per block (vLLM read through a probe on its scheduler's
    `schedule`); HF = its KV cache at the end of the `generate` call, padding included.
    The reserved pool (MiniServe, vLLM) is in run.json as `num_blocks`. Peak GPU bytes
    allocated (torch) for MiniServe and HF only; vLLM reserves memory up front.
- **Alternatives:** concurrency cap (`max_num_seqs = B`, all 192 submitted at once): not
  possible for HF; synthetic fixed-length prompts: breaks the content-matched design (EEW);
  vLLM blocks read after `step()`: misses blocks freed inside the step (undercounts).
- **Order:** these runs start only after the float32 equivalence result (correctness first).

### 2026-12-04 · Tooling · vLLM environment on Python 3.12 via uv
- **Finding:** Kaggle's image now has Python 3.13 (job logs); vllm 0.6.6.post1 has wheels for
  Python 3.9-3.12 only, so `pip install` in a 3.13 venv would fail.
- **Decision:** `scripts/vllm_job.sh` creates the venv with `uv venv --python 3.12` (uv fetches
  that Python if missing) and installs with `uv pip`. The pinned vLLM version is unchanged.
- **Alternatives:** a newer vLLM with 3.13 wheels (V1 engine, weaker T4 support; changes the
  approved pin); building 0.6.6 from source (slow, fragile).
- **Addendum (same day):** the first run then failed inside vLLM's tokenizer wrapper because
  the unbounded `transformers>=4.45.2` resolved to 5.x, which removed
  `all_special_tokens_extended`. `requirements-vllm.txt` now pins `transformers==4.47.1`
  (December 2024, contemporary with vLLM 0.6.6). Resolved offline with `uv pip compile` for
  Linux / Python 3.12: torch 2.5.1, xformers 0.0.28.post3, numpy 1.26.4. MiniServe's own
  environment is unaffected.

### 2026-12-04 · P1E · `paged_batched` attention backend (Part A of the approved plan)
- **Evidence:** M1 run 20261203T221920Z: decode step median 37.4 ms with 1 sequence, 834.6 ms
  with 64. A CPU op count on the tiny model attributes ~98% of the per-sequence growth to the
  reference attention's per-sequence loop (about 26 ops per sequence per layer).
- **Decision:** new backend `attention/batched.py` (`engine.attention_backend: paged_batched`).
  Sequences split into a decode group (query 1) and a chunk group (query > 1), so decodes are
  never padded to a prefill chunk. Per step, on the first layer: padded slot table
  `[G, L]`, mask `[G, 1, Q, L]` (key < context and causal, bottom-right aligned) and query rows,
  built on the CPU from host-side lists that `AttentionMetadata.for_paged` now keeps
  (`host`), copied to the device in one packed transfer and cached on the metadata
  (`plan_cache`) for the other layers. Per layer: K/V gather with one index op, one SDPA call
  with `enable_gqa=True`, valid rows copied out. The reference backend is unchanged and stays
  the default and the oracle; run.json records `attention_backend_requested` and the backend
  that ran, and a mismatch stops the run.
- **Alternatives:** one padded group for all sequences (decodes would pay for a 512-token chunk);
  per-layer metadata from device tensors (`.tolist()` waits for the GPU every layer); a Triton
  kernel reading blocks in place (no gather copy, but Linux-only and not testable on the
  laptop: deferred until profiling shows attention still dominates); CUDA graphs (deferred).
- **Trade-off:** each layer gathers K/V for every context position of every sequence, padded
  to the longest context in its group: temporary `2 * G * L * Hkv * D` elements per layer.
- **Tests:** float32 equality with the reference (atol 1e-5) for prefill, chunks, decodes,
  mixes, multi-token queries, GQA 4/4, 4/2, 4/1, block sizes 1/3/16, uneven contexts and 40
  random schedules; exact greedy equality of the two engines on both tiny models at batch 1, 4,
  16. GPU: both backends against HF (float32 32/32 gate, float16 bar unchanged at 95%), batched
  vs reference float32 logits within 1e-3 (approved), profiling and the sweep in one job.
- **Kaggle runner:** results/ is now a symlink into /kaggle/working (`results_mode: live` in
  job_info.json), so result files are part of the saved output as soon as they are written.
- **Outcome (T4, commit 1421516):** float32 gates pass (both backends 32/32 vs HF; batched vs
  reference max 1.79e-4); float16 28/32 for both (bar 31/32 not met, ties only); per-sequence
  decode cost 12.72 -> 0.257 ms; batch-64 throughput 73.3 -> 748.8 output tok/s; peak KV in use
  byte-identical; +115.8 MiB temporary memory at batch 64. Runs: gpu_equivalence
  20261204T035759Z/035805Z/035940Z/035946Z, profile_attention 20261204T040008Z, m1_batch_sweep
  20261204T040835Z. `reference` stays the default until the human decides.

### 2026-12-04 · P1F · Float16 gate: blocked by batch-dependent float16 matmuls (threshold unchanged)
- **Finding:** batched MiniServe 28/32 vs HF one-at-a-time (bar 31/32) for every attention
  path; HF batched against itself also 28/32; MiniServe one prompt at a time equals HF bit for
  bit (32/32, max logit diff 0); float32 attention and `allow_fp16_reduced_precision_reduction
  = False` do not help; a row's float16 linear-layer output changes once M >= 2 (gemv vs GEMM).
  Runs: fp16_diagnosis 20261204T084828Z, 20261204T102902Z; gpu_equivalence 20261204T1411..-1418.
- **Decision:** keep the gate and its 31/32 threshold; report it as BLOCKED. Add a separate
  one-prompt-at-a-time float16 guard (bar 31/32) that does pass, to catch real regressions.
- **Alternatives:** lower the threshold or count ties (changes the gate: not allowed); run the
  gate unbatched (drops the batching it exists to test); batch-invariant matmul kernels (the
  real fix; custom kernels, out of scope).

### 2026-12-04 · P1F · Part B: batched sampler
- **Decision:** one argmax + one host copy for greedy rows, one batched log_softmax + gather +
  one host copy for forced rows; sampled rows unchanged. Evidence: sampler syncs at batch 64
  39.2 -> 2.0 per step, decode step 51.98 -> 45.93 ms (profile_attention 20261204T103842Z,
  same session, 3 interleaved repeats). Tokens and GPU gate results unchanged.

### 2026-12-04 · P1F · Fused SDPA as an opt-in (`engine.attention_kernel: efficient`)
- **Decision:** paged_batched can expand K/V to the query heads and force the memory-efficient
  kernel (the only fused kernel on the T4; it needs equal head counts). Errors where it cannot
  run; default stays `default` (math SDPA). Same session: batch 64 773.9 -> 895.0 output tok/s,
  peak GPU memory -41 MiB (m1_batch_sweep 20261204T141834Z vs 20261204T144654Z); float32 32/32
  (gpu_equivalence 20261204T141406Z); but float16 one prompt at a time 27/32 (20261204T141815Z)
  where the default path gives 32/32, so it is not validated for float16.
- **Alternatives:** make it the default (fails a correctness guard); Triton kernel (deferred).

### 2026-12-04 · P1F · Validation status recorded per run
- **Decision:** `attention/validation.py` maps (executed backend, dtype) to the gates passed,
  with run IDs; run.json records it (`attention_validation`) and the run logs a warning when
  not passed. `reference` remains the default backend.

## Ideas

(Ideas that belong to later phases go here instead of being built now.)

- Fused `qkv_proj` and `gate_up_proj` weights (fewer, larger matmuls) once correctness is
  locked in; measure the effect on 0.5B–1.5B decode before keeping it.
- Cache cos/sin tables for all positions up to `max_model_len` instead of computing per step.
- Kaggle tool: one dataset per commit (`miniserve-code-<sha8>`) or pinned dataset versions,
  so several jobs can be queued at once; plus a cleanup command for old datasets.
- Paged reference backend: batch the per-sequence gathers (pad to the longest context) to cut
  Python overhead before writing the Triton kernel. (Done as `paged_batched`, phase 1E.)
- Fused decode attention (2026-12-04 evidence, profile 20261204T040008Z): at batch 64 the
  math SDPA (score matrix materialised; `aten::_scaled_dot_product_attention_math` dispatched,
  explicit mask + GQA) is still about half of device time. Options: try the memory-efficient
  SDPA kernel (e.g. K/V expanded to Hq heads, or a mask form it accepts) and check what the
  profiler dispatches; or the Triton in-place decode kernel (no gather, no padding).
- Part B: sampler done (P1F). Still open: one block-table transfer per step in
  `AttentionMetadata.for_paged` (b64 still makes 52.3 CUDA syncs per step, profile
  20261204T103842Z).
- Batch-invariant matmuls (fixed reduction order whatever the batch size) would let a batched
  float16 engine reproduce one-at-a-time results exactly; needed only if the float16 gate must
  pass while batching.
