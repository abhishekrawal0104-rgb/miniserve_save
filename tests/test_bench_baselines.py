"""HF and vLLM baselines on CPU: the shared timed runner, the HF runner on the tiny model, the
vLLM helpers without vLLM installed, and the system-specific config rules."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from miniserve.bench.experiment import ExperimentConfig
from miniserve.bench.offline import run_timed_offline
from miniserve.bench.records import Timing
from miniserve.bench.run import main as run_main
from miniserve.bench.schema import validate_raw, validate_summary
from miniserve.bench.vllm_crosscheck import llm_kwargs, sampling_kwargs, timing_from_output
from miniserve.config import ConfigError, EngineConfig, SchedulerConfig, from_dict
from miniserve.utils.runs import create_run, read_jsonl, resume_run
from tests.test_bench_runners import ENG, HIN, REPO_ROOT, _experiment_yaml, _fake_igb_data, _work

# ------------------------------------------------------------------ the shared timed runner


class _FakeSystem:
    """Times requests on a counter clock: 1 ms queue, 2 ms prefill, 1 ms per further token."""

    def __init__(self) -> None:
        self.t = 0.0
        self.calls: list[str] = []

    def now(self) -> float:
        return self.t

    def _time(self, w, start: float) -> Timing:
        return Timing(w.work_id, start, start + 1, start + 3, start + 3 + (w.n_out - 1),
                      len(w.prompt_ids), w.n_out)

    def one(self, w) -> Timing:
        self.calls.append(w.work_id)
        t = self._time(w, self.t)
        self.t = t.finish + 1
        return t

    def batch(self, items) -> list[Timing]:
        self.calls.extend(w.work_id for w in items)
        start = self.t
        out = [self._time(w, start) for w in items]
        self.t = max(t.finish for t in out) + 1
        return out


def test_timed_runner_writes_records_and_resumes(tiny_llama_dir: Path, tmp_path: Path) -> None:
    eng, hin = _work(tiny_llama_dir, "eng_Latn"), _work(tiny_llama_dir, "hin_Deva")
    run = create_run("b", {"x": 1}, seed=0, dtype="float16", attention_backend="fake",
                     results_root=tmp_path)
    fake = _FakeSystem()
    summary = run_timed_offline(eng, run=run, modes=["latency", "throughput"], repeats=3,
                                warmup=2, system="vllm", now=fake.now, one=fake.one,
                                batch=fake.batch)
    rows = read_jsonl(run.path / "raw.jsonl")
    assert len(rows) == len(eng) * 3 * 2
    assert len(fake.calls) == 2 + len(eng) * 3 * 2  # warm-up runs but is not recorded
    for r in rows:
        validate_raw(r)
        assert r["system"] == "vllm"
        assert r["queue_ms"] == 1 and r["prefill_ms"] == 2 and r["ttft_ms"] == 3
        assert r["decode_ms"] == r["n_out"] - 1
    validate_summary(summary)
    assert {"latency", "throughput"} <= summary["vllm"].keys()

    # Interrupted after English: resuming over everything runs only the Hindi work.
    fake2 = _FakeSystem()
    run_timed_offline(eng + hin, run=resume_run(run.path), modes=["latency", "throughput"],
                      repeats=3, warmup=0, system="vllm", now=fake2.now, one=fake2.one,
                      batch=fake2.batch)
    rows = read_jsonl(run.path / "raw.jsonl")
    assert len({r["work_id"] for r in rows}) == len(rows) == (len(eng) + len(hin)) * 3 * 2
    assert sorted(set(fake2.calls)) == sorted(w.work_id for w in hin)
    assert len(fake2.calls) == len(hin) * 3 * 2


def test_timed_runner_refuses_throughput_without_batch(tmp_path: Path) -> None:
    run = create_run("b", {"x": 1}, seed=0, dtype="float16", attention_backend="fake",
                     results_root=tmp_path)
    with pytest.raises(ValueError, match="no throughput"):
        run_timed_offline([], run=run, modes=["throughput"], repeats=3, warmup=0, system="hf",
                          now=lambda: 0.0, one=lambda w: None)


# ------------------------------------------------------------------ HF generate baseline


def test_hf_runner_generates_exactly_n_out_and_times_it(tiny_llama_dir: Path) -> None:
    from miniserve.bench.hf_baseline import HFRunner

    hf = HFRunner(EngineConfig(model=str(tiny_llama_dir), dtype="float32", device="cpu"))
    assert hf.meta()["attention_backend"] == "hf_sdpa"
    for w in _work(tiny_llama_dir, "hin_Deva"):
        t = hf.one(w)
        assert t.n_out == w.n_out and t.n_prompt == w.n_prompt
        assert t.arrival == t.first_scheduled < t.first_token <= t.finish


def test_hf_first_token_time_is_taken_at_the_first_new_token(
    tiny_llama_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """generate streams the prompt first, then one call per new token; the timer must skip the
    prompt. The clock returns the put() count, so the recorded value says which call set it."""
    from miniserve.bench import hf_baseline

    timers = []

    class Spy(hf_baseline._FirstTokenTimer):
        def __init__(self, now) -> None:
            super().__init__(lambda: float(self.calls))
            self.shapes: list[int] = []
            timers.append(self)

        def put(self, value) -> None:
            self.shapes.append(value.numel())
            super().put(value)

    monkeypatch.setattr(hf_baseline, "_FirstTokenTimer", Spy)
    hf = hf_baseline.HFRunner(EngineConfig(model=str(tiny_llama_dir), dtype="float32",
                                           device="cpu"))
    w = _work(tiny_llama_dir, "eng_Latn")[0]
    hf.one(w)
    (spy,) = timers
    assert spy.shapes == [w.n_prompt] + [1] * w.n_out  # prompt, then each new token
    assert spy.first_token == 2.0  # taken at the second put(): the first new token


def test_cli_runs_hf_system(tiny_llama_dir: Path, tmp_path: Path) -> None:
    _fake_igb_data(tmp_path / "data")
    cfg_path = _experiment_yaml(tmp_path, tiny_llama_dir, system="hf",
                                workload={"modes": ["latency"], "repeats": 3, "warmup": 1})
    run_dir = run_main(["--config", str(cfg_path), "--results-root", str(tmp_path / "results"),
                        "--data-dir", str(tmp_path / "data"), "--no-download"])
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "finished" and meta["system"] == "hf"
    assert meta["attention_backend"] == "hf_sdpa" and "transformers_version" in meta
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert "ratio_to_eng_Latn" in summary["hf"]["latency"]["hin_Deva"]
    for f in run_dir.rglob("*"):
        if f.is_file():
            content = f.read_text(encoding="utf-8")
            assert not any(s in content for s in ENG + HIN), f"text leaked into {f.name}"


# ------------------------------------------------------------------ vLLM helpers (no vLLM)


def test_vllm_module_does_not_import_vllm() -> None:
    import miniserve.bench.vllm_crosscheck  # noqa: F401

    assert "vllm" not in sys.modules


def test_vllm_sampling_emits_exactly_n_out_greedy_tokens() -> None:
    assert sampling_kwargs(7) == {"temperature": 0.0, "max_tokens": 7, "min_tokens": 7,
                                  "ignore_eos": True}


def test_vllm_kwargs_mirror_the_engine_config(tmp_path: Path) -> None:
    cfg = EngineConfig(model="m", dtype="float16", device="cuda", block_size=16, seed=3,
                       kv_fraction=0.8, scheduler=SchedulerConfig(max_num_seqs=64,
                                                                  max_num_batched_tokens=512))
    kw = llm_kwargs(cfg, tmp_path)
    assert kw == {"model": str(tmp_path), "tokenizer": str(tmp_path), "dtype": "float16",
                  "seed": 3, "gpu_memory_utilization": 0.8, "block_size": 16,
                  "max_num_seqs": 64, "max_num_batched_tokens": 512,
                  "enable_chunked_prefill": True}


def _output(n: int, **metrics) -> SimpleNamespace:
    m = {"arrival_time": 10.0, "first_scheduled_time": 10.5, "first_token_time": 10.75,
         "finished_time": 11.0, **metrics}
    return SimpleNamespace(metrics=SimpleNamespace(**m),
                           outputs=[SimpleNamespace(token_ids=list(range(n)))])


def test_vllm_timing_from_metrics_in_ms() -> None:
    t = timing_from_output(_output(4), "vllm-1", n_prompt=9, n_expected=4)
    assert (t.arrival, t.first_scheduled, t.first_token, t.finish) == (
        10000.0, 10500.0, 10750.0, 11000.0)
    assert (t.n_prompt, t.n_out) == (9, 4)


def test_vllm_timing_errors_instead_of_guessing() -> None:
    with pytest.raises(RuntimeError, match="metrics"):
        timing_from_output(_output(4, first_token_time=None), "r", 9, 4)
    with pytest.raises(RuntimeError, match="metrics"):
        timing_from_output(SimpleNamespace(metrics=None, outputs=[]), "r", 9, 4)
    with pytest.raises(RuntimeError, match="expected 5"):
        timing_from_output(_output(4), "r", 9, 5)


# ------------------------------------------------------------------ config rules


def test_system_specific_config_rules() -> None:
    base = {"name": "x", "engine": {"model": "m"},
            "data": {"source": "indicgenbench_flores_in", "split": "test",
                     "langs": ["eng_Latn"], "n_docs": 2}}
    from_dict(ExperimentConfig, {**base, "system": "vllm"})
    from_dict(ExperimentConfig, {**base, "system": "hf", "workload": {"modes": ["latency"]}})
    with pytest.raises(ConfigError, match="HF generate"):
        from_dict(ExperimentConfig, {**base, "system": "hf"})  # default modes include throughput
    with pytest.raises(ConfigError, match="online"):
        from_dict(ExperimentConfig, {**base, "system": "vllm",
                                     "workload": {"modes": ["online"]}})
    with pytest.raises(ConfigError, match="system"):
        from_dict(ExperimentConfig, {**base, "system": "tgi"})


@pytest.mark.parametrize("name,system", [("m1_english_baseline_hf", "hf"),
                                         ("m1_english_baseline_vllm", "vllm")])
def test_m1_baseline_configs_match_miniserve(name: str, system: str) -> None:
    from miniserve.config import load_yaml

    exp = REPO_ROOT / "configs" / "experiments"
    cfg = load_yaml(exp / f"{name}.yaml", ExperimentConfig)
    ref = load_yaml(exp / "m1_english_baseline.yaml", ExperimentConfig)
    assert cfg.system == system and cfg.name == ref.name
    assert cfg.engine == ref.engine and cfg.data == ref.data
    assert cfg.workload.repeats == ref.workload.repeats == 3


def test_requirements_vllm_pins_an_exact_version() -> None:
    lines = (REPO_ROOT / "requirements-vllm.txt").read_text(encoding="utf-8").splitlines()
    pins = [ln for ln in lines if ln.startswith("vllm")]
    assert len(pins) == 1 and "==" in pins[0]
    # transformers 5 breaks vLLM 0.6.6's tokenizer wrapper, so it is pinned below 5 there too
    (tf,) = [ln for ln in lines if ln.startswith("transformers")]
    assert tf.startswith("transformers==4.")
