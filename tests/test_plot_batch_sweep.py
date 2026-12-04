"""scripts/plot_batch_sweep.py on hand-made run folders."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import plot_batch_sweep as pbs  # noqa: E402

METRICS = ("ttft_ms", "decode_tokens_per_s", "output_tokens_per_s", "peak_kv_bytes")


def _cell(v: float) -> dict:
    return {"median": v, "ci_lo": v * 0.9, "ci_hi": v * 1.1, "n": 3}


def _run(root: Path, system: str, run_id: str, mode: str = "batch",
         backend: str | None = None) -> Path:
    d = root / run_id
    d.mkdir()
    block = {f"b{b}": {"eng_Latn": {m: _cell(b * 10.0 + i) for i, m in enumerate(METRICS)}}
             for b in (1, 4)}
    (d / "summary.json").write_text(json.dumps({system: {mode: block}}), encoding="utf-8")
    (d / "run.json").write_text(json.dumps({"run_id": run_id, "attention_backend": backend}),
                               encoding="utf-8")
    return d


def test_plot_writes_one_figure_for_several_systems(tmp_path: Path) -> None:
    runs = [_run(tmp_path, "miniserve", "r1"), _run(tmp_path, "vllm", "r2")]
    system, run_id, by_size = pbs.load_series(runs[1], "eng_Latn")
    assert (system, run_id, sorted(by_size)) == ("vllm", "r2", [1, 4])
    out = pbs.plot(runs, "eng_Latn", tmp_path / "fig" / "sweep.png")
    assert out.is_file() and out.stat().st_size > 10_000


def test_plot_refuses_runs_without_batch_results(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no batch-sweep"):
        pbs.load_series(_run(tmp_path, "hf", "r3", mode="latency"), "eng_Latn")


def test_miniserve_runs_are_labelled_by_attention_backend(tmp_path: Path) -> None:
    ref = _run(tmp_path, "miniserve", "r4", backend="paged_reference")
    bat = _run(tmp_path, "miniserve", "r5", backend="paged_batched")
    keys = [pbs.load_series(r, "eng_Latn")[0] for r in (ref, bat)]
    assert keys == ["miniserve:paged_reference", "miniserve:paged_batched"]
    assert len({pbs.COLORS[k] for k in keys}) == 2
    assert pbs.plot([ref, bat], "eng_Latn", tmp_path / "two.png").is_file()
