"""Results folders: one directory per run, with metadata and append-only JSONL outputs.

Layout (ARCHITECTURE §9)::

    results/<experiment>/<YYYYMMDDTHHMMSSZ>/
        config.yaml   resolved configuration
        run.json      provenance: git, seed, versions, GPU, dtype, backend, start/end time
        raw.jsonl     one record per request (written with JsonlWriter); never text

Runs are resumable (GPU notebook sessions time out): ``resume_run`` reopens a folder,
``completed_keys`` reads which work items are already written, and ``iter_pending`` yields
only the rest. JSONL lines are flushed and fsync'ed one by one, so a crash loses at most the
line being written; a half-written last line is moved to ``<name>.corrupt`` on reopen.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import platform
import re
import subprocess
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, TypeVar

import yaml

import miniserve
from miniserve.config import to_dict

logger = logging.getLogger(__name__)

RUN_ID_FORMAT = "%Y%m%dT%H%M%SZ"
_EXPERIMENT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_DEFAULT_REPO_DIR = Path(__file__).resolve().parents[3]  # src/miniserve/utils -> repo root
COMMIT_FILE = "MINISERVE_COMMIT"  # written by scripts/kaggle_job.py next to the uploaded code

REQUIRED_RUN_KEYS: frozenset[str] = frozenset(
    {
        "run_id",
        "experiment",
        "status",
        "seed",
        "dtype",
        "attention_backend",
        "start_time",
        "end_time",
        "resumes",
        "git_commit",
        "git_dirty",
        "git_error",
        "python_version",
        "platform",
        "torch_version",
        "cuda_version",
        "gpu_name",
        "gpu_driver",
        "miniserve_version",
    }
)

T = TypeVar("T")


class RunError(RuntimeError):
    """Raised when a run folder cannot be created or resumed safely."""


def utc_now() -> datetime:
    return datetime.now(UTC)


# --------------------------------------------------------------------------- environment


def git_info(repo_dir: Path) -> dict[str, Any]:
    """Commit hash and dirty flag, or nulls plus ``git_error`` explaining why they are missing.

    ``git_dirty`` counts modified *tracked* files only: untracked files (such as new results
    folders) do not change the code that ran.

    Without a .git folder (code uploaded to Kaggle by scripts/kaggle_job.py as ``git archive``),
    the commit comes from the archive's ``MINISERVE_COMMIT`` file; that upload refuses
    uncommitted changes, so the code is clean. ``git_commit_source`` says which was used.
    """
    try:
        commit = _git(repo_dir, "rev-parse", "HEAD")
        status = _git(repo_dir, "status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = str(getattr(exc, "stderr", "") or exc).strip()
        commit_file = repo_dir / COMMIT_FILE
        if commit_file.is_file():
            return {"git_commit": commit_file.read_text(encoding="utf-8").strip(),
                    "git_dirty": False, "git_error": detail, "git_commit_source": COMMIT_FILE}
        return {"git_commit": None, "git_dirty": None, "git_error": detail,
                "git_commit_source": None}
    return {"git_commit": commit, "git_dirty": bool(status), "git_error": None,
            "git_commit_source": "git"}


def _git(repo_dir: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=repo_dir, check=True, capture_output=True, text=True, timeout=30
    )
    return result.stdout.strip()


def torch_info() -> dict[str, Any]:
    """torch/CUDA versions and the GPU actually visible ("cpu" when there is none)."""
    import torch  # local import: keeps `import miniserve.utils.runs` cheap

    has_cuda = torch.cuda.is_available()
    return {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if has_cuda else "cpu",
        "gpu_driver": _nvidia_driver() if has_cuda else None,
    }


def _nvidia_driver() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("could not read the NVIDIA driver version: %s", exc)
        return None
    return out.strip().splitlines()[0] if out.strip() else None


def collect_env(repo_dir: Path | None = None) -> dict[str, Any]:
    """All machine/software provenance recorded in run.json."""
    return {
        **git_info(repo_dir or _DEFAULT_REPO_DIR),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        **torch_info(),
        "miniserve_version": miniserve.__version__,
    }


# --------------------------------------------------------------------------- JSONL


class JsonlWriter:
    """Append-only JSON-lines writer. Each record is flushed and fsync'ed immediately."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _quarantine_partial_line(self.path)
        self._fh = open(self.path, "a", encoding="utf-8", newline="\n")

    def write(self, record: Mapping[str, Any]) -> None:
        if not isinstance(record, Mapping):
            raise TypeError(f"JSONL records must be mappings, got {type(record).__name__}")
        line = json.dumps(dict(record), ensure_ascii=False, allow_nan=False)
        self._fh.write(line + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> JsonlWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def _quarantine_partial_line(path: Path) -> None:
    """If the file does not end in a newline, move the unfinished tail to ``<name>.corrupt``."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return
    cut = data.rfind(b"\n") + 1  # 0 when the whole file is one partial line
    tail = data[cut:]
    corrupt = path.with_name(path.name + ".corrupt")
    with open(corrupt, "ab") as fh:
        fh.write(tail + b"\n")
    with open(path, "r+b") as fh:
        fh.truncate(cut)
    logger.warning(
        "%s ended with a partial line (%d bytes, probably an interrupted write); moved it to %s",
        path,
        len(tail),
        corrupt,
    )


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read every record; a missing file is an empty list. Malformed lines raise."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def completed_keys(path: str | Path, key: str) -> set[Any]:
    """Values of ``key`` already written to a JSONL file (the resumable work-item ids)."""
    done: set[Any] = set()
    for i, record in enumerate(read_jsonl(path)):
        if key not in record:
            raise KeyError(f"{path}: record {i} has no {key!r} field")
        done.add(record[key])
    return done


def iter_pending(
    items: Iterable[T], done: set[Any], key: Callable[[T], Hashable]
) -> Iterator[T]:
    """Yield the items whose key is not in ``done``, in their original order."""
    skipped = 0
    for item in items:
        if key(item) in done:
            skipped += 1
            continue
        yield item
    if skipped:
        logger.info("resume: skipped %d completed work items", skipped)


# --------------------------------------------------------------------------- run folders


@dataclass
class Run:
    """Handle to one results folder."""

    path: Path
    run_id: str
    experiment: str

    @property
    def meta_path(self) -> Path:
        return self.path / "run.json"

    def jsonl(self, name: str) -> JsonlWriter:
        return JsonlWriter(self.path / name)

    def read_meta(self) -> dict[str, Any]:
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    def update_meta(self, **fields: Any) -> None:
        meta = self.read_meta()
        meta.update(fields)
        _write_json_atomic(self.meta_path, meta)

    def finish(self, status: str = "finished") -> None:
        self.update_meta(status=status, end_time=utc_now().isoformat())
        logger.info("run %s/%s %s", self.experiment, self.run_id, status)


def create_run(
    experiment: str,
    config: Any,
    *,
    seed: int,
    dtype: str,
    attention_backend: str,
    results_root: str | Path = "results",
    repo_dir: Path | None = None,
    now: datetime | None = None,
) -> Run:
    """Create ``results_root/experiment/<UTC timestamp>/`` with config.yaml and run.json.

    ``dtype`` and ``attention_backend`` are what the run *actually* uses, not what was asked
    for. Raises ``RunError`` instead of overwriting an existing folder.
    """
    if not _EXPERIMENT_NAME.fullmatch(experiment):
        raise RunError(f"experiment name {experiment!r} must be a plain folder name")
    start = (now or utc_now()).astimezone(UTC)
    run_id = start.strftime(RUN_ID_FORMAT)
    path = Path(results_root) / experiment / run_id
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise RunError(f"run folder {path} already exists; refusing to overwrite it") from exc

    config_dict = to_dict(config) if dataclasses.is_dataclass(config) else dict(config)
    with open(path / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(config_dict, fh, sort_keys=False, allow_unicode=True)

    meta = {
        "run_id": run_id,
        "experiment": experiment,
        "status": "running",
        "seed": seed,
        "dtype": dtype,
        "attention_backend": attention_backend,
        "start_time": start.isoformat(),
        "end_time": None,
        "resumes": [],
        **collect_env(repo_dir),
    }
    _write_json_atomic(path / "run.json", meta)
    logger.info("created run %s (git %s)", path, meta["git_commit"] or meta["git_error"])
    return Run(path=path, run_id=run_id, experiment=experiment)


def resume_run(path: str | Path) -> Run:
    """Reopen an existing run folder and record the resume time in run.json."""
    path = Path(path)
    meta_path = path / "run.json"
    if not meta_path.is_file():
        raise RunError(f"cannot resume {path}: no run.json found")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    run = Run(path=path, run_id=meta["run_id"], experiment=meta["experiment"])
    run.update_meta(status="running", resumes=[*meta.get("resumes", []), utc_now().isoformat()])
    logger.info("resumed run %s", path)
    return run


def _write_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    """Write via a temp file + rename so a crash never leaves a half-written run.json."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
