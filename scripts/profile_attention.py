"""Profile MiniServe decode steps per attention backend and batch size (phase 1E).

    python scripts/profile_attention.py                       # Qwen2.5-0.5B, float16, CUDA
    python scripts/profile_attention.py --resume results/profile_attention/<run_id>

For each (backend, batch size): submit B requests with synthetic token ids (``--prompt-len``
prompt tokens, forced outputs; no dataset text), run until every request is decoding, run
``--warmup`` decode steps, then time ``--steps`` decode steps (each ``engine.step`` waits for the
GPU before returning) and profile ``--steps`` more with ``torch.profiler``.

Written to ``results/profile_attention/<run_id>/``:
- ``measurements.jsonl``: one row per (backend, batch size), appended as soon as it is done
  (``--resume`` skips finished rows): step latencies, requested and executed backend, the SDPA
  ops PyTorch dispatched, CUDA sync/copy call counts, op and kernel counts per step, device time
  by op, peak memory above the steady state (temporary buffers), KV bytes in use, contexts;
- ``profile_<backend>_b<B>.txt``: the profiler's op table (top 40 by device time).
Nothing is interpreted here; names are what the profiler reports.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from miniserve.config import EngineConfig, SchedulerConfig  # noqa: E402
from miniserve.engine import LLMEngine  # noqa: E402
from miniserve.utils.runs import JsonlWriter, completed_keys, create_run, resume_run  # noqa: E402

logger = logging.getLogger("profile_attention")
MODEL_SPEC = REPO / "configs" / "models" / "qwen2.5-0.5b-instruct.yaml"
SDPA_OPS = ("aten::_scaled_dot_product_flash_attention",
            "aten::_scaled_dot_product_efficient_attention",
            "aten::_scaled_dot_product_cudnn_attention",
            "aten::_scaled_dot_product_flash_attention_for_cpu",
            "aten::_scaled_dot_product_attention_math")


def _decoding(engine: LLMEngine, reqs) -> bool:
    return all(len(r.output_ids) >= 1 for r in reqs)


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def profile_one(engine: LLMEngine, *, batch: int, steps: int, warmup: int, prompt_len: int,
                seed: int = 0) -> tuple[dict[str, Any], str]:
    """(measurement row, profiler table) for one engine and batch size."""
    device = str(engine.config.device)
    on_cuda = device.startswith("cuda")
    g = torch.Generator().manual_seed(seed)
    vocab = engine.model.args.vocab_size
    n_out = 1 + warmup + 2 * steps + 1  # never finishes inside the measured window
    reqs = [engine.add_request(torch.randint(0, vocab, (prompt_len,), generator=g).tolist(),
                               forced_output_ids=torch.randint(0, vocab, (n_out,),
                                                               generator=g).tolist())
            for _ in range(batch)]
    while not _decoding(engine, reqs):
        engine.step()
    for _ in range(warmup):
        engine.step()
    contexts_start = [r.num_computed_tokens for r in reqs]

    step_ms = []
    for _ in range(steps):
        _sync(device)
        t0 = time.perf_counter()
        engine.step()  # synchronises before returning
        step_ms.append((time.perf_counter() - t0) * 1000.0)

    if on_cuda:
        _sync(device)
        steady = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if on_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    engine.reset_kv_peak()
    with torch.profiler.profile(activities=activities) as prof:
        for _ in range(steps):
            engine.step()
    events = prof.key_averages()
    peak_extra = (torch.cuda.max_memory_allocated(device) - steady) if on_cuda else None

    def count(pred) -> int:
        return sum(e.count for e in events if pred(e.key))

    device_ms = sorted(((e.key, e.self_device_time_total / 1000.0) for e in events
                        if getattr(e, "self_device_time_total", 0) > 0),
                       key=lambda kv: -kv[1])
    row = {
        "backend_requested": engine.config.attention_backend,
        "backend_executed": engine.attention_backend,
        "batch_size": batch,
        "dtype": engine.config.dtype,
        "device": torch.cuda.get_device_name(0) if on_cuda else "cpu",
        "prompt_len": prompt_len,
        "context_start": [min(contexts_start), max(contexts_start)],
        "warmup_steps": warmup,
        "steps": steps,
        "step_ms": step_ms,
        "step_ms_median": statistics.median(step_ms),
        "step_ms_p90": sorted(step_ms)[int(0.9 * (len(step_ms) - 1))],
        "sdpa_ops": {name: count(lambda k, n=name: k == n) for name in SDPA_OPS
                     if count(lambda k, n=name: k == n)},
        "aten_ops_per_step": count(lambda k: k.startswith("aten::")) / steps,
        "cuda_sync_calls_per_step": count(lambda k: "Synchronize" in k) / steps,
        "cuda_memcpy_calls_per_step": count(lambda k: "Memcpy" in k) / steps,
        "kernel_launches_per_step": count(lambda k: k in ("cudaLaunchKernel",
                                                          "cuLaunchKernel")) / steps,
        "device_ms_top": device_ms[:15],
        "device_ms_total": sum(ms for _, ms in device_ms),
        "peak_temporary_bytes": peak_extra,
        "kv_bytes_in_use_peak": engine.peak_kv_bytes,
        "num_kv_blocks": engine.num_blocks,
    }
    sort_by = "self_device_time_total" if on_cuda else "self_cpu_time_total"
    return row, events.table(sort_by=sort_by, row_limit=40)


def engine_config(backend: str, device: str) -> EngineConfig:
    spec = yaml.safe_load(MODEL_SPEC.read_text(encoding="utf-8"))
    return EngineConfig(model=spec["hf_id"], revision=spec["revision"], dtype="float16",
                        device=device, block_size=16, kv_fraction=0.9,
                        attention_backend=backend, seed=0,
                        scheduler=SchedulerConfig(max_num_seqs=64, max_num_batched_tokens=512))


def main(argv: list[str] | None = None) -> Path:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backends", default="reference,paged_batched")
    parser.add_argument("--batch-sizes", default="1,64")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--resume")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("error: CUDA is not available; this profile is for the GPU only")
    backends = args.backends.split(",")
    sizes = [int(b) for b in args.batch_sizes.split(",")]
    config = {"backends": backends, "batch_sizes": sizes, "steps": args.steps,
              "warmup": args.warmup, "prompt_len": args.prompt_len,
              "engine": asdict(engine_config("reference", "cuda")),
              "inputs": "synthetic token ids (torch.randint, seed 0), forced outputs"}
    run = resume_run(args.resume) if args.resume else create_run(
        "profile_attention", config, seed=0, dtype="float16",
        attention_backend=",".join(backends), results_root=args.results_root)
    out = run.path / "measurements.jsonl"
    done = completed_keys(out, "key") if out.exists() else set()
    for backend in backends:
        todo = [b for b in sizes if f"{backend}:b{b}" not in done]
        if not todo:
            continue
        for b in todo:  # a fresh engine per batch size: same state for every measurement
            engine = LLMEngine.from_config(engine_config(backend, "cuda"))
            row, table = profile_one(engine, batch=b, steps=args.steps, warmup=args.warmup,
                                     prompt_len=args.prompt_len)
            if row["backend_executed"] != {"reference": "paged_reference"}.get(backend, backend):
                raise RuntimeError(f"requested {backend!r}, engine ran {row['backend_executed']!r}")
            (run.path / f"profile_{backend}_b{b}.txt").write_text(table, encoding="utf-8")
            with JsonlWriter(out) as w:
                w.write({"key": f"{backend}:b{b}", **row})
            logger.info("%s b%d: median step %.1f ms, sdpa %s", backend, b,
                        row["step_ms_median"], row["sdpa_ops"])
            del engine
            torch.cuda.empty_cache()
    run.finish()
    (run.path / "summary.json").write_text(json.dumps(
        {r["key"]: {k: r[k] for k in ("step_ms_median", "step_ms_p90", "aten_ops_per_step",
                                      "kernel_launches_per_step", "cuda_sync_calls_per_step",
                                      "sdpa_ops", "peak_temporary_bytes", "device_ms_total")}
         for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())},
        indent=2) + "\n", encoding="utf-8")
    logger.info("profile written to %s", run.path)
    return run.path


if __name__ == "__main__":
    main()
