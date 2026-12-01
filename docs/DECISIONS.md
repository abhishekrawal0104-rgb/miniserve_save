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

## Ideas

(Ideas that belong to later phases go here instead of being built now.)
