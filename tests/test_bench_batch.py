"""Batch-size sweep (workload mode "batch", approved 2026-12-03).

The documents of each language are split into waves of B requests. A wave is submitted at once
and the next starts when it has finished. Per request: TTFT, decode tokens/s. Per wave: peak KV
bytes in use (and peak GPU memory where it means something). Per (B, language, repeat):
output tokens/s, answers/s and EEW/s over the summed wave times.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from miniserve.bench.experiment import ExperimentConfig
from miniserve.bench.offline import run_offline, run_timed_offline, submit
from miniserve.bench.records import WaveResult
from miniserve.bench.report import write_report
from miniserve.bench.run import main as run_main
from miniserve.bench.schema import validate_raw, validate_summary
from miniserve.bench.summary import summarize
from miniserve.config import ConfigError, from_dict, load_yaml
from miniserve.kv_cache.cache_engine import bytes_per_block
from miniserve.models.args import ModelArgs
from miniserve.models.loader import read_hf_config
from miniserve.utils.runs import create_run, read_jsonl, resume_run
from tests.test_bench_baselines import _FakeSystem
from tests.test_bench_runners import REPO_ROOT, _engine, _experiment_yaml, _fake_igb_data, _work

ENG = "eng_Latn"


def _run(tmp_path: Path, name: str = "batch"):
    return create_run(name, {"x": 1}, seed=0, dtype="float32", attention_backend="fake",
                      results_root=tmp_path)


# ------------------------------------------------------------------ engine: peak KV in use


def test_engine_peak_kv_is_the_blocks_one_request_held(tiny_llama_dir: Path) -> None:
    engine = _engine(tiny_llama_dir)  # block_size 4
    per_block = bytes_per_block(engine.model.args, 4, torch.float32)
    assert engine.peak_kv_bytes == 0
    w = _work(tiny_llama_dir, ENG)[0]
    submit(engine, w)
    engine.run_until_complete()
    # the last output token is never fed back, so it never gets a KV slot
    blocks = math.ceil((w.n_prompt + w.n_out - 1) / 4)
    assert engine.peak_kv_bytes == blocks * per_block

    engine.reset_kv_peak()
    assert engine.peak_kv_bytes == 0  # nothing is running any more
    submit(engine, w)
    submit(engine, w)  # two identical requests side by side hold twice the blocks
    engine.run_until_complete()
    assert engine.peak_kv_bytes == 2 * blocks * per_block


# ------------------------------------------------------------------ MiniServe batch mode


def test_miniserve_batch_mode_records_waves_and_resumes(tiny_llama_dir: Path,
                                                        tmp_path: Path) -> None:
    work = _work(tiny_llama_dir, ENG)  # 4 documents
    run = _run(tmp_path)
    summary = run_offline(_engine(tiny_llama_dir), work, run=run, modes=["batch"], repeats=3,
                          warmup=1, batch_sizes=[1, 2])
    rows = read_jsonl(run.path / "raw.jsonl")
    assert len(rows) == len(work) * 3 * 2
    for r in rows:
        validate_raw(r)
        assert r["mode"] == "batch" and r["wave_peak_kv_bytes"] > 0
        assert r["wave_peak_gpu_bytes"] is None  # CPU: no GPU memory to report
    assert len({r["work_id"] for r in rows}) == len(rows)

    for b in (1, 2):
        waves: dict[tuple, list] = {}
        for r in rows:
            if r["batch_size"] == b:
                waves.setdefault((r["repeat"], r["wave"]), []).append(r)
        assert len(waves) == 3 * len(work) // b
        for members in waves.values():
            assert len(members) == b
            assert len({m["arrival_ms"] for m in members}) == 1  # submitted together
            assert len({m["wave_peak_kv_bytes"] for m in members}) == 1
    single = {(r["repeat"], r["item_id"]): r["wave_peak_kv_bytes"]
              for r in rows if r["batch_size"] == 1}
    for r in rows:
        if r["batch_size"] == 2:
            assert r["wave_peak_kv_bytes"] >= single[(r["repeat"], r["item_id"])]

    validate_summary(summary)
    cell = summary["miniserve"]["batch"]["b2"][ENG]
    assert {"ttft_ms", "decode_tokens_per_s", "output_tokens_per_s", "answers_per_s",
            "eew_per_s", "peak_kv_bytes"} <= cell.keys()
    assert "peak_gpu_bytes" not in cell
    assert cell["answers_per_s"]["n"] == 3  # one value per repeat

    run_offline(_engine(tiny_llama_dir), work, run=resume_run(run.path), modes=["batch"],
                repeats=3, warmup=1, batch_sizes=[1, 2])
    assert len(read_jsonl(run.path / "raw.jsonl")) == len(rows), "finished waves are not redone"


def test_batch_mode_requires_batch_sizes(tiny_llama_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="batch_sizes"):
        run_offline(_engine(tiny_llama_dir), _work(tiny_llama_dir, ENG), run=_run(tmp_path),
                    modes=["batch"], repeats=3, warmup=0)


# ------------------------------------------------------------------ timed systems (HF, vLLM)


class _FakeWaveSystem(_FakeSystem):
    def __init__(self) -> None:
        super().__init__()
        self.waves: list[int] = []

    def wave(self, items) -> WaveResult:
        self.waves.append(len(items))
        return WaveResult(self.batch(items), peak_kv_bytes=1000 * len(items),
                          peak_gpu_bytes=5000)


def test_timed_batch_mode_warms_up_each_size_and_records_wave_peaks(tiny_llama_dir: Path,
                                                                    tmp_path: Path) -> None:
    work = _work(tiny_llama_dir, ENG)
    run = _run(tmp_path)
    fake = _FakeWaveSystem()
    summary = run_timed_offline(work, run=run, modes=["batch"], repeats=3, warmup=0,
                                system="hf", now=fake.now, one=fake.one, wave=fake.wave,
                                batch_sizes=[2, 4])
    rows = read_jsonl(run.path / "raw.jsonl")
    assert len(rows) == len(work) * 3 * 2
    # one untimed warm-up wave per batch size, then 3 repeats of every wave
    assert fake.waves == [2] + [2] * (3 * 2) + [4] + [4] * 3
    for r in rows:
        validate_raw(r)
        assert r["wave_peak_kv_bytes"] == 1000 * r["batch_size"]
        assert r["wave_peak_gpu_bytes"] == 5000
    assert summary["hf"]["batch"]["b4"][ENG]["peak_gpu_bytes"]["median"] == 5000

    fake2 = _FakeWaveSystem()
    run_timed_offline(work, run=resume_run(run.path), modes=["batch"], repeats=3, warmup=0,
                      system="hf", now=fake2.now, one=fake2.one, wave=fake2.wave,
                      batch_sizes=[2, 4])
    assert fake2.waves == [] and len(read_jsonl(run.path / "raw.jsonl")) == len(rows)


def test_timed_runner_refuses_batch_mode_without_wave(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no batch mode"):
        run_timed_offline([], run=_run(tmp_path), modes=["batch"], repeats=3, warmup=0,
                          system="hf", now=lambda: 0.0, one=lambda w: None, batch_sizes=[1])


# ------------------------------------------------------------------ summary arithmetic


def _rec(rep: int, wave: int, item: str, arrival: float, first: float, finish: float,
         n_out: int, kv: int) -> dict:
    return {
        "system": "x", "mode": "batch", "repeat": rep, "work_id": f"x:{rep}:{item}",
        "request_id": f"r{rep}{item}", "item_id": item, "lang": ENG, "client_id": "c",
        "n_prompt": 10, "n_out": n_out, "eew_in": 3, "eew_out": 2, "native_words_out": 2,
        "chars_out": 9, "arrival_ms": arrival, "first_scheduled_ms": arrival,
        "first_token_ms": first, "finish_ms": finish, "queue_ms": 0.0,
        "ttft_ms": first - arrival, "prefill_ms": first - arrival, "decode_ms": finish - first,
        "total_ms": finish - arrival, "num_preemptions": 0, "spec_proposed": 0,
        "spec_accepted": 0, "finish_reason": "length", "sum_logprob": None,
        "batch_size": 2, "wave": wave, "wave_peak_kv_bytes": kv, "wave_peak_gpu_bytes": None,
    }


def test_batch_summary_sums_tokens_over_summed_wave_times() -> None:
    records = []
    for rep in range(3):
        records += [
            _rec(rep, 0, "a", 0.0, 2.0, 10.0, 5, 100),  # wave 0 lasts 20 ms
            _rec(rep, 0, "b", 0.0, 2.0, 20.0, 7, 100),
            _rec(rep, 1, "c", 30.0, 32.0, 35.0, 3, 300),  # wave 1 lasts 20 ms
            _rec(rep, 1, "d", 30.0, 32.0, 50.0, 4, 300),
        ]
    for r in records:
        validate_raw(r)
    cell = summarize(records)["x"]["batch"]["b2"][ENG]
    validate_summary(cell)
    assert cell["output_tokens_per_s"]["median"] == pytest.approx(19 / 0.040)
    assert cell["answers_per_s"]["median"] == pytest.approx(4 / 0.040)
    assert cell["eew_per_s"]["median"] == pytest.approx(8 / 0.040)
    assert cell["peak_kv_bytes"]["median"] == 300  # max over waves, per repeat
    # per request: (n_out - 1) / decode time, e.g. request a: 4 tokens in 8 ms = 500 tokens/s
    assert cell["decode_tokens_per_s"]["n"] == 12
    per_request = sorted([4 / 8e-3, 6 / 18e-3, 2 / 3e-3, 3 / 18e-3])
    assert per_request[0] <= cell["decode_tokens_per_s"]["median"] <= per_request[-1]


def test_decode_tokens_per_s_is_also_reported_in_latency_mode() -> None:
    recs = [{**_rec(rep, 0, "a", 0.0, 2.0, 10.0, 5, 1), "mode": "latency"} for rep in range(3)]
    for r in recs:
        for k in ("batch_size", "wave", "wave_peak_kv_bytes", "wave_peak_gpu_bytes"):
            del r[k]
    cell = summarize(recs)["x"]["latency"][ENG]
    assert cell["decode_tokens_per_s"]["median"] == pytest.approx(500.0)


# ------------------------------------------------------------------ HF: one padded generate


def test_hf_wave_pads_left_and_times_each_request_at_its_own_last_token(
    tiny_llama_dir: Path,
) -> None:
    from miniserve.bench.hf_baseline import HFRunner
    from miniserve.config import EngineConfig

    base = _work(tiny_llama_dir, ENG)
    items = [replace(base[0], forced_ids=base[0].forced_ids[:2]),
             replace(base[1], prompt_ids=base[1].prompt_ids[:-2]),
             replace(base[2], forced_ids=base[2].forced_ids + base[2].forced_ids)]
    hf = HFRunner(EngineConfig(model=str(tiny_llama_dir), dtype="float32", device="cpu"))
    res = hf.wave(items)
    assert [t.n_out for t in res.timings] == [w.n_out for w in items]
    assert [t.n_prompt for t in res.timings] == [w.n_prompt for w in items]
    assert len({t.arrival for t in res.timings}) == 1
    assert len({t.first_token for t in res.timings}) == 1  # one batch: one first step
    by_len = sorted(zip(items, res.timings, strict=True), key=lambda p: p[0].n_out)
    assert [t.finish for _, t in by_len] == sorted(t.finish for _, t in by_len)
    for t in res.timings:
        assert t.arrival == t.first_scheduled < t.first_token <= t.finish

    args = ModelArgs.from_hf_config(read_hf_config(tiny_llama_dir))
    longest = max(w.n_prompt for w in items)
    steps = max(w.n_out for w in items)
    per_token = 2 * args.num_layers * args.num_kv_heads * args.head_dim * 4  # float32
    # every row holds the padded prompt plus every generated token except the last one
    assert res.peak_kv_bytes == len(items) * (longest + steps - 1) * per_token
    assert res.peak_gpu_bytes is None


def test_hf_wave_of_one_matches_one(tiny_llama_dir: Path) -> None:
    from miniserve.bench.hf_baseline import HFRunner
    from miniserve.config import EngineConfig

    hf = HFRunner(EngineConfig(model=str(tiny_llama_dir), dtype="float32", device="cpu"))
    w = _work(tiny_llama_dir, ENG)[0]
    (t,) = hf.wave([w]).timings
    assert (t.n_prompt, t.n_out) == (w.n_prompt, w.n_out)


# ------------------------------------------------------------------ vLLM: blocks after schedule


class _FakeVllmEngine:
    """Each live request holds 10 of 100 blocks; finished requests are freed inside step()."""

    def __init__(self) -> None:
        self.live: dict[str, list] = {}
        self.free = 100
        self.cache_config = SimpleNamespace(num_gpu_blocks=100, block_size=16)
        self.t = 0.0
        self.scheduler = [SimpleNamespace(
            schedule=self._schedule,
            block_manager=SimpleNamespace(get_num_free_gpu_blocks=lambda: self.free))]

    def _schedule(self):
        self.free = 100 - 10 * len(self.live)
        return "scheduled"

    def add_request(self, request_id, prompt, params) -> None:
        self.live[request_id] = [params["max_tokens"], 0, self.t, len(prompt["prompt_token_ids"])]

    def has_unfinished_requests(self) -> bool:
        return bool(self.live)

    def step(self):
        assert self.scheduler[0].schedule() == "scheduled"
        self.t += 1.0
        outs = []
        for rid, state in list(self.live.items()):
            state[1] += 1
            if state[1] == state[0]:
                del self.live[rid]
                m = SimpleNamespace(arrival_time=state[2], first_scheduled_time=state[2],
                                    first_token_time=state[2] + 1, finished_time=self.t)
                outs.append(SimpleNamespace(request_id=rid, finished=True, metrics=m,
                                            outputs=[SimpleNamespace(token_ids=[0] * state[0])]))
        self.free = 100 - 10 * len(self.live)  # freed before step() returns
        return outs


def test_vllm_wave_reads_blocks_right_after_each_schedule() -> None:
    from miniserve.bench.vllm_crosscheck import VLLMRunner

    fake = _FakeVllmEngine()
    original = fake.scheduler[0].schedule
    runner = VLLMRunner.__new__(VLLMRunner)
    runner.llm = SimpleNamespace(llm_engine=fake)
    runner._vllm = SimpleNamespace(SamplingParams=lambda **kw: kw)
    runner._count = 0
    runner.kv_bytes_per_block = 1000
    w = SimpleNamespace(prompt_ids=[1, 2, 3], n_out=1, work_id="a")
    res = runner.wave([w, replace_ns(w, n_out=3), replace_ns(w, n_out=2)])
    # 3 requests live in the first step: 30 blocks. Read after step() it would look like 20.
    assert res.peak_kv_bytes == 30 * 1000
    assert res.peak_gpu_bytes is None
    assert [t.n_out for t in res.timings] == [1, 3, 2]  # in submission order
    assert fake.scheduler[0].schedule == original  # the probe is removed afterwards


def replace_ns(ns: SimpleNamespace, **kw) -> SimpleNamespace:
    return SimpleNamespace(**{**vars(ns), **kw})


# ------------------------------------------------------------------ config and CLI


def _cfg(**over) -> dict:
    base = {"name": "x", "engine": {"model": "m", "scheduler": {"max_num_seqs": 4,
                                                                 "max_num_batched_tokens": 64}},
            "data": {"source": "indicgenbench_flores_in", "split": "test",
                     "langs": [ENG], "n_docs": 8},
            "workload": {"modes": ["batch"], "batch_sizes": [1, 2, 4]}}
    for k, v in over.items():
        base = {**base, k: {**base[k], **v} if isinstance(v, dict) else v}
    return base


def test_batch_config_rules() -> None:
    from_dict(ExperimentConfig, _cfg())
    from_dict(ExperimentConfig, _cfg(system="hf"))
    from_dict(ExperimentConfig, _cfg(system="vllm"))
    with pytest.raises(ConfigError, match="divide"):
        from_dict(ExperimentConfig, _cfg(data={"n_docs": 6}))  # 6 is not a multiple of 4
    with pytest.raises(ConfigError, match="max_num_seqs"):
        from_dict(ExperimentConfig, _cfg(workload={"batch_sizes": [8], "modes": ["batch"]},
                                         data={"n_docs": 8}))
    from_dict(ExperimentConfig, _cfg(system="hf", workload={"batch_sizes": [8],
                                                            "modes": ["batch"]}))
    for bad in ([], [0], [2, 2]):
        with pytest.raises(ConfigError, match="batch_sizes"):
            from_dict(ExperimentConfig, _cfg(workload={"batch_sizes": bad, "modes": ["batch"]}))


def test_cli_runs_batch_mode_and_report(tiny_llama_dir: Path, tmp_path: Path) -> None:
    _fake_igb_data(tmp_path / "data")
    path = _experiment_yaml(tmp_path, tiny_llama_dir)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["data"]["langs"], cfg["data"]["n_docs"] = [ENG], 4
    cfg["workload"] = {"modes": ["batch"], "batch_sizes": [1, 2], "repeats": 3, "warmup": 1}
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run_dir = run_main(["--config", str(path), "--results-root", str(tmp_path / "results"),
                        "--data-dir", str(tmp_path / "data"), "--no-download"])
    report = write_report(run_dir).read_text(encoding="utf-8")
    assert "batch size" in report and "peak KV MiB" in report
    assert (run_dir / "figures" / "miniserve_batch_output_tokens_per_s.png").is_file()


def test_m1_batch_sweep_configs_share_model_data_and_sizes() -> None:
    exp = REPO_ROOT / "configs" / "experiments"
    ref = load_yaml(exp / "m1_batch_sweep.yaml", ExperimentConfig)
    assert ref.system == "miniserve"
    assert ref.workload.modes == ["batch"] and ref.workload.batch_sizes == [1, 4, 16, 64]
    assert ref.workload.repeats >= 3 and ref.data.n_docs == 192
    m1 = load_yaml(exp / "m1_english_baseline.yaml", ExperimentConfig)
    assert ref.engine == m1.engine
    assert (ref.data.source, ref.data.langs, ref.data.p, ref.data.q) == (
        m1.data.source, m1.data.langs, m1.data.p, m1.data.q)
    for name, system in (("m1_batch_sweep_hf", "hf"), ("m1_batch_sweep_vllm", "vllm")):
        cfg = load_yaml(exp / f"{name}.yaml", ExperimentConfig)
        assert cfg.system == system and cfg.name == ref.name
        assert cfg.engine == ref.engine and cfg.data == ref.data and cfg.workload == ref.workload



def test_batched_sweep_config_differs_from_the_baseline_only_in_backend() -> None:
    from dataclasses import replace

    exp = REPO_ROOT / "configs" / "experiments"
    base = load_yaml(exp / "m1_batch_sweep.yaml", ExperimentConfig)
    new = load_yaml(exp / "m1_batch_sweep_batched.yaml", ExperimentConfig)
    assert (base.engine.attention_backend, new.engine.attention_backend) == (
        "reference", "paged_batched")
    assert replace(new.engine, attention_backend="reference") == base.engine
    assert (new.name, new.data, new.workload, new.system) == (
        base.name, base.data, base.workload, base.system)


def test_efficient_sweep_config_differs_from_the_batched_one_only_in_kernel() -> None:
    from dataclasses import replace

    exp = REPO_ROOT / "configs" / "experiments"
    bat = load_yaml(exp / "m1_batch_sweep_batched.yaml", ExperimentConfig)
    eff = load_yaml(exp / "m1_batch_sweep_batched_efficient.yaml", ExperimentConfig)
    assert eff.engine.attention_kernel == "efficient" and bat.engine.attention_kernel == "default"
    assert replace(eff.engine, attention_kernel="default") == bat.engine
    assert (eff.name, eff.data, eff.workload, eff.system) == (
        bat.name, bat.data, bat.workload, bat.system)
