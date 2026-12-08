"""Tests for miniserve.utils.runs: run folders, run.json metadata, JSONL writers, resume."""

from __future__ import annotations

import json
import re
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from miniserve.config import EngineConfig, load_yaml
from miniserve.utils.runs import (
    REQUIRED_RUN_KEYS,
    JsonlWriter,
    RunError,
    completed_keys,
    create_run,
    iter_pending,
    read_jsonl,
    resume_run,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXED_NOW = datetime(2027, 2, 1, 9, 30, 5, tzinfo=UTC)


def _new_run(tmp_path: Path, **kwargs):
    defaults = dict(
        experiment="dummy",
        config=EngineConfig(model="tiny", dtype="float32", device="cpu"),
        seed=1234,
        dtype="float32",
        attention_backend="reference",
        results_root=tmp_path / "results",
        repo_dir=REPO_ROOT,
    )
    defaults.update(kwargs)
    return create_run(**defaults)


def test_dummy_run_writes_a_complete_folder(tmp_path: Path) -> None:
    """Phase 0 acceptance: a run folder with config.yaml, run.json and a JSONL output."""
    cfg = EngineConfig(model="tiny", dtype="float32", device="cpu")
    run = _new_run(tmp_path, config=cfg)
    with run.jsonl("raw.jsonl") as w:
        w.write({"request_id": "r0", "lang": "eng_Latn", "n_prompt": 12})
    run.finish()

    assert run.path == tmp_path / "results" / "dummy" / run.run_id
    assert re.fullmatch(r"\d{8}T\d{6}Z", run.run_id)
    assert load_yaml(run.path / "config.yaml", EngineConfig) == cfg

    meta = json.loads((run.path / "run.json").read_text(encoding="utf-8"))
    missing = REQUIRED_RUN_KEYS - meta.keys()
    assert not missing, f"run.json missing keys: {missing}"
    assert meta["run_id"] == run.run_id
    assert meta["experiment"] == "dummy"
    assert meta["seed"] == 1234
    assert meta["dtype"] == "float32"
    assert meta["attention_backend"] == "reference"
    assert meta["status"] == "finished"
    assert meta["python_version"].count(".") == 2
    assert isinstance(meta["torch_version"], str)
    assert meta["gpu_name"] == "cpu" or isinstance(meta["gpu_name"], str)
    assert re.fullmatch(r"[0-9a-f]{40}", meta["git_commit"])
    assert isinstance(meta["git_dirty"], bool)
    assert meta["git_error"] is None
    start = datetime.fromisoformat(meta["start_time"])
    end = datetime.fromisoformat(meta["end_time"])
    assert start.tzinfo is not None and end >= start

    assert read_jsonl(run.path / "raw.jsonl") == [
        {"request_id": "r0", "lang": "eng_Latn", "n_prompt": 12}
    ]


def test_config_may_be_a_plain_mapping(tmp_path: Path) -> None:
    run = _new_run(tmp_path, config={"experiment": "dummy", "repeats": 3})
    assert yaml.safe_load((run.path / "config.yaml").read_text(encoding="utf-8")) == {
        "experiment": "dummy",
        "repeats": 3,
    }


def test_run_id_is_utc_timestamp(tmp_path: Path) -> None:
    run = _new_run(tmp_path, now=FIXED_NOW)
    assert run.run_id == "20270201T093005Z"


def test_run_id_collision_raises_instead_of_overwriting(tmp_path: Path) -> None:
    _new_run(tmp_path, now=FIXED_NOW)
    with pytest.raises(RunError, match="already exists"):
        _new_run(tmp_path, now=FIXED_NOW)
    _new_run(tmp_path, now=FIXED_NOW + timedelta(seconds=1))  # a different second is fine


def test_outside_git_repo_records_error_not_silence(tmp_path: Path) -> None:
    not_a_repo = tmp_path / "plain"
    not_a_repo.mkdir()
    run = _new_run(tmp_path, repo_dir=not_a_repo)
    meta = run.read_meta()
    assert meta["git_commit"] is None
    assert meta["git_dirty"] is None
    assert isinstance(meta["git_error"], str) and meta["git_error"]
    assert meta["git_commit_source"] is None


def test_kaggle_code_archive_records_commit_from_its_commit_file(tmp_path: Path) -> None:
    """scripts/kaggle_job.py uploads `git archive HEAD` (no .git) plus MINISERVE_COMMIT and
    refuses uncommitted changes, so that file is the commit the GPU run used."""
    archive = tmp_path / "unpacked"
    archive.mkdir()
    (archive / "MINISERVE_COMMIT").write_text("9018d43abc\n", encoding="utf-8")
    meta = _new_run(tmp_path, repo_dir=archive).read_meta()
    assert meta["git_commit"] == "9018d43abc"
    assert meta["git_dirty"] is False
    assert meta["git_commit_source"] == "MINISERVE_COMMIT"
    assert meta["git_error"]  # why git itself could not answer is still recorded


def test_dirty_flag_tracks_modified_files_only(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "test")
    (repo / "a.txt").write_text("one", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-q", "-m", "init")

    clean = _new_run(tmp_path, repo_dir=repo, now=FIXED_NOW)
    assert clean.read_meta()["git_dirty"] is False

    (repo / "untracked.txt").write_text("new results file", encoding="utf-8")
    still_clean = _new_run(tmp_path, repo_dir=repo, now=FIXED_NOW + timedelta(seconds=1))
    assert still_clean.read_meta()["git_dirty"] is False

    (repo / "a.txt").write_text("two", encoding="utf-8")
    dirty = _new_run(tmp_path, repo_dir=repo, now=FIXED_NOW + timedelta(seconds=2))
    assert dirty.read_meta()["git_dirty"] is True


def test_jsonl_appends_across_reopen(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    with JsonlWriter(path) as w:
        w.write({"i": 0})
    with JsonlWriter(path) as w:
        w.write({"i": 1, "text_free": "हिन्दी id ok"})
    assert read_jsonl(path) == [{"i": 0}, {"i": 1, "text_free": "हिन्दी id ok"}]


def test_jsonl_rejects_non_mapping(tmp_path: Path) -> None:
    with JsonlWriter(tmp_path / "x.jsonl") as w, pytest.raises(TypeError):
        w.write(["not", "a", "dict"])  # type: ignore[arg-type]


def test_truncated_last_line_is_quarantined(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    path.write_text('{"i": 0}\n{"i": 1}\n{"i": 2, "half', encoding="utf-8")
    with JsonlWriter(path) as w:
        w.write({"i": 2})
    assert read_jsonl(path) == [{"i": 0}, {"i": 1}, {"i": 2}]
    corrupt = path.with_name("raw.jsonl.corrupt")
    assert corrupt.read_text(encoding="utf-8") == '{"i": 2, "half\n'


def test_read_jsonl_on_missing_file_is_empty(tmp_path: Path) -> None:
    assert read_jsonl(tmp_path / "nope.jsonl") == []


def test_resume_skips_completed_items(tmp_path: Path) -> None:
    run = _new_run(tmp_path)
    items = [{"item_id": f"it{i}", "lang": "hin_Deva"} for i in range(5)]

    with run.jsonl("raw.jsonl") as w:  # first session "times out" after two items
        for item in items[:2]:
            w.write({"item_id": item["item_id"], "n_tokens": 7})

    resumed = resume_run(run.path)
    done = completed_keys(resumed.path / "raw.jsonl", "item_id")
    assert done == {"it0", "it1"}
    pending = list(iter_pending(items, done, key=lambda it: it["item_id"]))
    assert [p["item_id"] for p in pending] == ["it2", "it3", "it4"]

    with resumed.jsonl("raw.jsonl") as w:
        for item in pending:
            w.write({"item_id": item["item_id"], "n_tokens": 7})
    resumed.finish()

    rows = read_jsonl(run.path / "raw.jsonl")
    assert [r["item_id"] for r in rows] == ["it0", "it1", "it2", "it3", "it4"]
    meta = resumed.read_meta()
    assert len(meta["resumes"]) == 1
    assert meta["status"] == "finished"


def test_resume_of_missing_run_raises(tmp_path: Path) -> None:
    with pytest.raises(RunError, match="run.json"):
        resume_run(tmp_path / "does-not-exist")


def test_completed_keys_requires_the_key(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    with JsonlWriter(path) as w:
        w.write({"other": 1})
    with pytest.raises(KeyError, match="item_id"):
        completed_keys(path, "item_id")


def test_experiment_name_must_be_a_plain_folder_name(tmp_path: Path) -> None:
    with pytest.raises(RunError, match="experiment"):
        _new_run(tmp_path, experiment="../escape")
