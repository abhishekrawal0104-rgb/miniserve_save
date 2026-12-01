# Phase 0 — Project setup: how it works

## What exists after P0

| File | Role |
|---|---|
| `pyproject.toml` | Packaging (hatchling, `src/` layout), extras `dev`/`bench`/`gpu`, ruff and pytest config |
| `.github/workflows/ci.yml` | CPU CI: install CPU torch, `ruff check`, `pytest -m "not gpu and not slow"` |
| `src/miniserve/config.py` | `EngineConfig` (+ nested `SchedulerConfig`, `SpecConfig`, `QuantConfig`), strict YAML I/O |
| `src/miniserve/utils/runs.py` | Results folders, `run.json` provenance, append-only JSONL, resume helpers |
| `tests/tiny_models.py`, `tests/conftest.py` | Tiny random Llama/Qwen2 models saved to a temp dir |
| `docs/DECISIONS.md` | Every non-obvious choice, plus an Ideas list |

## How the code works

### Configuration (`config.py`)

- Each config is a `@dataclass` whose `__post_init__` calls `validate()`, so even
  `EngineConfig(model="m", block_size=-1)` fails immediately.
- `from_dict(cls, data)` walks the dataclass fields using `typing.get_type_hints`:
  1. it rejects keys that are not fields (an unknown key is an error, never ignored);
  2. it converts each value against its annotation (`_convert`): `X | None`, `Literal[...]`,
     nested dataclasses (recursion with a dotted prefix such as `scheduler.`), `bool`, `int`,
     `float`, `str`. `bool` is rejected for `int` fields because `True` is an `int` in Python;
  3. it builds the instance *without* `__post_init__` and calls `validate(prefix)`, so error
     messages carry the full path (`scheduler.max_num_batched_tokens: must be >= ...`).
- `save_yaml` uses `dataclasses.asdict` with `sort_keys=False` so files read in field order;
  `load_yaml(save_yaml(cfg)) == cfg` is tested.

### Run folders (`utils/runs.py`)

- `create_run(experiment, config, seed=, dtype=, attention_backend=)` makes
  `results/<experiment>/<YYYYMMDDTHHMMSSZ>/`, writes `config.yaml` and `run.json`, and refuses
  to overwrite an existing folder.
- `run.json` merges the caller's facts (seed, dtype, backend actually used) with
  `collect_env()`: git commit and dirty flag, Python, platform, torch, CUDA version, GPU name
  (or `"cpu"`), NVIDIA driver, MiniServe version, start/end times and a `resumes` list.
  It is written atomically (temp file + `os.replace`).
- `JsonlWriter` appends one JSON object per line, then `flush()` + `os.fsync()`. On open it
  checks the last byte: if the file does not end with `\n`, the previous process died mid-write,
  so the tail moves to `<name>.corrupt` (logged, not deleted).
- Resume: `resume_run(path)` → `completed_keys(path/"raw.jsonl", "item_id")` →
  `iter_pending(items, done, key=...)`. The output file itself is the checkpoint.

### Tiny models (`tests/tiny_models.py`)

- `LlamaConfig`/`Qwen2Config` with hidden 64, 2 layers, 4 heads (head_dim 16), 2 KV heads (GQA
  group 2), vocab 512, intermediate 128. Seeded with `torch.manual_seed(0)`, saved as
  safetensors with `save_pretrained`. Llama is untied, Qwen2 tied (and has q/k/v biases), so
  P1 can test both lm_head paths and the bias path without any downloads.

## Design choices and trade-offs

- **Hand-written validation vs pydantic:** about 60 lines, no new dependency, and full control
  over error messages. The cost is supporting only the annotation types we use.
- **Strict unknown keys:** typos fail loudly. The cost is that old configs break when a field
  is renamed, which is what we want for reproducibility.
- **Second-resolution run IDs:** match ARCHITECTURE §9 exactly. Two runs in the same second
  collide, so creation raises rather than overwriting.
- **fsync per line:** a little slower, but output is about one line per request, and lost GPU
  time costs far more.
- **`git_dirty` ignores untracked files:** otherwise the results folders would mark every run as
  dirty.

## Likely interview questions

1. **Why a `src/` layout?** Tests import the *installed* package, not the working folder, so
   packaging mistakes (missing modules) show up in tests instead of in production.
2. **Why are unknown config keys errors?** `max_num_seq: 8` (typo) would silently use the
   default 64 and measure a different configuration from the one reported. Strictness turns
   that into a crash with the dotted path.
3. **Why reject `True` for an `int` field?** `bool` subclasses `int`, so `isinstance(True, int)`
   is true; `block_size: yes` in YAML would become `1`.
4. **What makes a run reproducible here?** The resolved `config.yaml`, the seed, the git commit
   *and* dirty flag, library versions, GPU and driver, dtype and the attention backend actually
   used.
5. **How does resume work after a Kaggle timeout?** Reopen the same folder, read the work-item
   ids already in `raw.jsonl`, skip them, and append the rest; `run.json` logs each resume.
6. **What if the session dies mid-write?** Every line is fsync'ed, so at most one partial line
   exists; on reopen it is moved to `.corrupt` and the file again ends on a record boundary.
7. **Why write `run.json` with temp file + rename?** `os.replace` is atomic on one filesystem,
   so readers see either the old or the new file, never half of one.
8. **Why does CI install torch from the CPU index?** The default Linux wheel brings several GB
   of CUDA libraries that a CPU runner cannot use.
9. **Why tiny random models instead of real ones in tests?** No downloads, no gated access, and
   they run in well under a second. Correctness against `transformers` does not need trained
   weights, only identical weights in both implementations.
10. **Why is the dirty flag computed without untracked files?** Untracked files (new results)
    do not change the code that ran; modified tracked files do.
