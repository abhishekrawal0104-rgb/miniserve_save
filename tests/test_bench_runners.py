"""Offline/online runners, the experiment CLI and the report, end to end on the tiny model."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from miniserve.bench.data import SOURCES, ParallelItem
from miniserve.bench.experiment import ExperimentConfig
from miniserve.bench.offline import run_offline
from miniserve.bench.online import run_online
from miniserve.bench.report import write_report
from miniserve.bench.run import main as run_main
from miniserve.bench.schema import validate_raw, validate_summary
from miniserve.bench.workloads import build_documents, build_online_workload, build_requests
from miniserve.config import ConfigError, EngineConfig, SchedulerConfig, from_dict
from miniserve.engine import LLMEngine
from miniserve.models.loader import load_model
from miniserve.utils.runs import create_run, read_jsonl, resume_run

REPO_ROOT = Path(__file__).resolve().parents[1]
ENG = [f"english sentence number {i} has words" for i in range(12)]
HIN = [f"हिन्दी वाक्य {i}" for i in range(12)]


def _items() -> list[ParallelItem]:
    return [
        ParallelItem(f"t:{i}", None, {"eng_Latn": e, "hin_Deva": h})
        for i, (e, h) in enumerate(zip(ENG, HIN, strict=True))
    ]


def _engine(model_dir: Path) -> LLMEngine:
    cfg = EngineConfig(
        model=str(model_dir), dtype="float32", device="cpu", block_size=4,
        scheduler=SchedulerConfig(max_num_seqs=4, max_num_batched_tokens=64),
    )
    return LLMEngine(load_model(model_dir, dtype=torch.float32, device="cpu").eval(), cfg,
                     num_blocks=256)


def _work(model_dir: Path, lang: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    docs, _ = build_documents(_items(), p=2, q=1)
    items = {i.item_id: i for i in _items()}
    return build_requests(docs, items, lang,
                          lambda t: tok(t, add_special_tokens=False)["input_ids"])


def test_offline_runner_writes_valid_records_and_resumes(tiny_llama_dir: Path,
                                                         tmp_path: Path) -> None:
    work = _work(tiny_llama_dir, "hin_Deva") + _work(tiny_llama_dir, "eng_Latn")
    run = create_run("bench", {"x": 1}, seed=0, dtype="float32",
                     attention_backend="paged_reference", results_root=tmp_path)
    summary = run_offline(_engine(tiny_llama_dir), work[:5], run=run,
                          modes=["latency", "throughput"], repeats=3, warmup=1)

    rows = read_jsonl(run.path / "raw.jsonl")
    assert len(rows) == 5 * 3 * 2
    for row in rows:
        validate_raw(row)
        assert row["n_out"] == len(next(w for w in work if w.doc_id == row["item_id"]
                                        and w.lang == row["lang"]).forced_ids)
        assert row["ttft_ms"] > 0 and row["decode_ms"] >= 0
    validate_summary(summary)
    assert "throughput" in summary["miniserve"] and "latency" in summary["miniserve"]
    steps = read_jsonl(run.path / "steps.jsonl")
    assert steps and {"mode", "repeat"} <= steps[0].keys()

    # Resume: a second call over the full list runs only the missing work items.
    resumed = resume_run(run.path)
    run_offline(_engine(tiny_llama_dir), work, run=resumed, modes=["latency", "throughput"],
                repeats=3, warmup=1)
    rows = read_jsonl(run.path / "raw.jsonl")
    ids = [r["work_id"] for r in rows]
    assert len(ids) == len(set(ids)), "no work item may be recorded twice"
    lat = [r for r in rows if r["mode"] == "latency"]
    assert len(lat) == len(work) * 3
    thr = [r for r in rows if r["mode"] == "throughput"]
    assert len(thr) == 5 * 3, "throughput repeats are atomic: finished repeats are not redone"


def test_online_runner(tiny_llama_dir: Path, tmp_path: Path) -> None:
    reqs = {lang: _work(tiny_llama_dir, lang) for lang in ("eng_Latn", "hin_Deva")}
    wl = build_online_workload(reqs, mix={"eng_Latn": 0.5, "hin_Deva": 0.5}, n_requests=8,
                               rate_per_s=200.0, clients_per_lang=2, seed=0)
    run = create_run("online", {"x": 1}, seed=0, dtype="float32",
                     attention_backend="paged_reference", results_root=tmp_path)
    run_online(_engine(tiny_llama_dir), wl, run=run, repeat=0)
    rows = read_jsonl(run.path / "raw.jsonl")
    assert len(rows) == 8
    for row in rows:
        validate_raw(row)
        assert row["mode"] == "online"
        assert row["first_scheduled_ms"] >= row["arrival_ms"]
        assert row["queue_ms"] >= 0


def _experiment_yaml(tmp_path: Path, model_dir: Path, **overrides) -> Path:
    cfg = {
        "name": "tiny_cli",
        "engine": {
            "model": str(model_dir), "dtype": "float32", "device": "cpu", "block_size": 4,
            "kv_budget_bytes": 1 << 20,
            "scheduler": {"max_num_seqs": 4, "max_num_batched_tokens": 64},
        },
        "data": {"source": "indicgenbench_flores_in", "split": "test",
                 "langs": ["eng_Latn", "hin_Deva"], "n_docs": 3, "p": 2, "q": 1},
        "workload": {"modes": ["latency", "throughput"], "repeats": 3, "warmup": 1},
        **overrides,
    }
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def _fake_igb_data(data_dir: Path) -> None:
    local = data_dir / "indicgenbench_flores_in" / SOURCES["indicgenbench_flores_in"].revision[:12]
    local.mkdir(parents=True)
    examples = [{"source": e, "target": h, "lang": "hi", "translation_direction": "enxx"}
                for e, h in zip(ENG, HIN, strict=True)]
    (local / "flores_en_hi_test.json").write_text(json.dumps({"examples": examples}),
                                                  encoding="utf-8")


def test_cli_runs_an_experiment_and_report(tiny_llama_dir: Path, tmp_path: Path) -> None:
    _fake_igb_data(tmp_path / "data")
    cfg_path = _experiment_yaml(tmp_path, tiny_llama_dir)
    run_dir = run_main(["--config", str(cfg_path), "--results-root", str(tmp_path / "results"),
                        "--data-dir", str(tmp_path / "data"), "--no-download"])
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "finished"
    assert meta["attention_backend"] == "paged_reference" and meta["dtype"] == "float32"
    assert meta["data_source"] == "indicgenbench_flores_in"
    assert meta["data_revision"] == SOURCES["indicgenbench_flores_in"].revision
    assert meta["grouping"] == "consecutive" and meta["num_blocks"] > 0
    assert meta["data_normalization"] == "NFC"
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    validate_summary(summary)
    lat = summary["miniserve"]["latency"]
    assert {"eng_Latn", "hin_Deva"} <= lat.keys()
    assert "ratio_to_eng_Latn" in lat["hin_Deva"]
    # Nothing in the results folder contains the dataset text.
    for f in run_dir.rglob("*"):
        if f.is_file() and f.suffix in {".json", ".jsonl", ".yaml", ".txt", ".md"}:
            content = f.read_text(encoding="utf-8")
            assert not any(s in content for s in ENG + HIN), f"text leaked into {f.name}"

    report = write_report(run_dir)
    assert report.name == "report.md" and "hin_Deva" in report.read_text(encoding="utf-8")
    assert list((run_dir / "figures").glob("*.png"))


def test_experiment_config_is_strict(tiny_llama_dir: Path) -> None:
    base = {"name": "x", "engine": {"model": "m"},
            "data": {"source": "indicgenbench_flores_in", "split": "test",
                     "langs": ["eng_Latn"], "n_docs": 2}}
    from_dict(ExperimentConfig, base)
    with pytest.raises(ConfigError, match="data.source"):
        from_dict(ExperimentConfig, {**base, "data": {**base["data"], "source": "wiki"}})
    with pytest.raises(ConfigError, match="workload.repeats"):
        from_dict(ExperimentConfig, {**base, "workload": {"repeats": 2}})
    with pytest.raises(ConfigError, match="workload.modes"):
        from_dict(ExperimentConfig, {**base, "workload": {"modes": ["fast"]}})
    with pytest.raises(ConfigError, match="engine.blocksize"):
        from_dict(ExperimentConfig, {**base, "engine": {"model": "m", "blocksize": 4}})


def test_m1_config_is_valid() -> None:
    from miniserve.config import load_yaml

    cfg = load_yaml(REPO_ROOT / "configs" / "experiments" / "m1_english_baseline.yaml",
                    ExperimentConfig)
    assert cfg.engine.dtype == "float16" and cfg.data.langs == ["eng_Latn"]
    model = yaml.safe_load((REPO_ROOT / "configs/models/qwen2.5-0.5b-instruct.yaml").read_text())
    assert (cfg.engine.model, cfg.engine.revision) == (model["hf_id"], model["revision"])


def test_gpu_run_refuses_without_cuda(tmp_path: Path) -> None:
    if torch.cuda.is_available():
        pytest.skip("checks the no-CUDA path")
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "gpu_run.py"), "--config", "x.yaml"],
        capture_output=True, text=True, cwd=tmp_path,
    )
    assert proc.returncode != 0 and "CUDA" in proc.stderr
