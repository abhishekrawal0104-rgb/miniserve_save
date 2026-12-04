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
import gc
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


class LegacySampler:
    """The sampler before Part B (commit 6b126f9), kept here only for in-session A/B timing:
    one argmax copy, then one log_softmax and one .item() per forced request."""

    def __init__(self, current) -> None:
        self._current = current  # sampled rows and release() go to the real sampler

    def sample(self, logits, requests):
        results = {}
        greedy_ids = logits.argmax(dim=-1).tolist()
        for i, req in enumerate(requests):
            if req.forced_output_ids is not None:
                token = req.forced_output_ids[len(req.output_ids)]
                results[req.request_id] = (
                    token, torch.log_softmax(logits[i].float(), dim=-1)[token].item())
            elif req.sampling.greedy:
                results[req.request_id] = (greedy_ids[i], None)
            else:
                results[req.request_id] = (self._current._sample_one(logits[i], req), None)
        return results

    def release(self, request_id: str) -> None:
        self._current.release(request_id)


PHASES = {"schedule": ("scheduler", "schedule"), "model": ("runner", "execute"),
          "sample": ("sampler", "sample"), "update": ("scheduler", "update")}


def tag_phases(engine: LLMEngine) -> None:
    """Wrap the engine's step phases in profiler ranges (on this engine instance only)."""
    for tag, (owner, method) in PHASES.items():
        obj = getattr(engine, owner)
        real = getattr(obj, method)

        def wrapped(*args, _real=real, _tag=f"phase:{tag}", **kwargs):
            with torch.profiler.record_function(_tag):
                return _real(*args, **kwargs)

        setattr(obj, method, wrapped)


def counts_by_phase(prof, steps: int) -> dict[str, dict[str, float]]:
    """Per step: CUDA syncs, memcpys and kernel launches under each phase range."""
    out: dict[str, dict[str, float]] = {}
    kinds = {"syncs": lambda n: "Synchronize" in n, "memcpys": lambda n: "Memcpy" in n,
             "launches": lambda n: n in ("cudaLaunchKernel", "cuLaunchKernel")}
    for e in prof.events():
        kind = next((k for k, f in kinds.items() if f(e.name)), None)
        if kind is None:
            continue
        p, phase = e.cpu_parent, "other"
        while p is not None:
            if p.name.startswith("phase:"):
                phase = p.name[6:]
                break
            p = p.cpu_parent
        out.setdefault(phase, dict.fromkeys(kinds, 0.0))[kind] += 1 / steps
    return out


def gpu_state() -> dict[str, float | None]:
    """SM clock (MHz), temperature (C) and power (W) from nvidia-smi, or None."""
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             check=True, timeout=10).stdout.splitlines()[0]
        clock, temp, power = (float(x) for x in out.split(","))
        return {"sm_clock_mhz": clock, "temp_c": temp, "power_w": power}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {"sm_clock_mhz": None, "temp_c": None, "power_w": None}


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
    tag_phases(engine)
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
        "by_phase_per_step": counts_by_phase(prof, steps),
        "device_ms_top": device_ms[:15],
        "device_ms_total": sum(ms for _, ms in device_ms),
        "peak_temporary_bytes": peak_extra,
        "kv_bytes_in_use_peak": engine.peak_kv_bytes,
        "num_kv_blocks": engine.num_blocks,
    }
    sort_by = "self_device_time_total" if on_cuda else "self_cpu_time_total"
    return row, events.table(sort_by=sort_by, row_limit=40)


def _attn_variant(name: str):
    """The shipped attention ("math": no patch) or a diagnostic SDPA patch."""
    from contextlib import nullcontext

    if name == "math":
        return nullcontext()
    sys.path.insert(0, str(REPO / "scripts"))
    from diagnose_fp16 import patched_sdpa

    return patched_sdpa(name)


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
    parser.add_argument("--samplers", default="current",
                        help="comma-separated: current, legacy (the pre-Part-B sampler)")
    parser.add_argument("--attn", default="math",
                        help="comma-separated SDPA variants for paged_batched: math (as "
                             "shipped), efficient (K/V expanded, memory-efficient kernel forced; "
                             "diagnostic patch from diagnose_fp16.py)")
    parser.add_argument("--repeats", type=int, default=1,
                        help="interleaved repeats; backend order alternates every repeat")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--resume")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("error: CUDA is not available; this profile is for the GPU only")
    backends = args.backends.split(",")
    sizes = [int(b) for b in args.batch_sizes.split(",")]
    config = {"backends": backends, "samplers": args.samplers.split(","),
              "attn": args.attn.split(","),
              "repeats": args.repeats, "batch_sizes": sizes, "steps": args.steps,
              "warmup": args.warmup, "prompt_len": args.prompt_len,
              "engine": asdict(engine_config("reference", "cuda")),
              "inputs": "synthetic token ids (torch.randint, seed 0), forced outputs"}
    run = resume_run(args.resume) if args.resume else create_run(
        "profile_attention", config, seed=0, dtype="float16",
        attention_backend=",".join(backends), results_root=args.results_root)
    out = run.path / "measurements.jsonl"
    done = completed_keys(out, "key") if out.exists() else set()
    plan = []  # interleaved: every repeat visits each size, backends in alternating order
    samplers = args.samplers.split(",")
    attns = args.attn.split(",")
    variants = [(bk, sm, at) for bk in backends for sm in samplers for at in attns
                if at == "math" or bk == "paged_batched"]
    for rep in range(args.repeats):
        for b in sizes:
            for backend, sampler, attn in (variants if rep % 2 == 0 else variants[::-1]):
                plan.append((rep, b, backend, sampler, attn))
    for rep, b, backend, sampler, attn in plan:
        key = f"{backend}:{sampler}:{attn}:b{b}:r{rep}"
        if key in done:
            continue
        engine = LLMEngine.from_config(engine_config(backend, "cuda"))  # fresh: same state
        if sampler == "legacy":
            engine.sampler = LegacySampler(engine.sampler)
        before = gpu_state()
        with _attn_variant(attn):
            row, table = profile_one(engine, batch=b, steps=args.steps, warmup=args.warmup,
                                     prompt_len=args.prompt_len)
        row.update(repeat=rep, sampler=sampler, attn=attn, gpu_before=before,
                   gpu_after=gpu_state())
        if row["backend_executed"] != {"reference": "paged_reference"}.get(backend, backend):
            raise RuntimeError(f"requested {backend!r}, engine ran {row['backend_executed']!r}")
        (run.path / f"profile_{backend}_{sampler}_{attn}_b{b}_r{rep}.txt").write_text(
            table, encoding="utf-8")
        with JsonlWriter(out) as w:
            w.write({"key": key, **row})
        logger.info("%s: median step %.2f ms, sdpa %s, gpu %s", key, row["step_ms_median"],
                    row["sdpa_ops"], row["gpu_after"])
        del engine
        gc.collect()  # the phase wrappers form reference cycles; free the KV pool now
        torch.cuda.empty_cache()
    run.finish()
    (run.path / "summary.json").write_text(json.dumps(
        {r["key"]: {k: r.get(k) for k in ("step_ms_median", "step_ms_p90", "aten_ops_per_step",
                                          "kernel_launches_per_step", "cuda_sync_calls_per_step",
                                          "by_phase_per_step", "sdpa_ops", "peak_temporary_bytes",
                                          "device_ms_total", "gpu_before", "gpu_after")}
         for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())},
        indent=2) + "\n", encoding="utf-8")
    logger.info("profile written to %s", run.path)
    return run.path


if __name__ == "__main__":
    main()
