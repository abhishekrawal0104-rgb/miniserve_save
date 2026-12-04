"""The same workload through vLLM (the M1 cross-check). The only module that imports ``vllm``.

vLLM pins its own ``torch``, so it lives in a separate virtual environment
(``requirements-vllm.txt``; ``scripts/vllm_job.sh`` builds it on Kaggle). ``vllm`` is imported
inside ``VLLMRunner`` only, so the rest of this module (and its tests) work without it.

Forced decoding is emulated by generating exactly ``n_out`` tokens (``ignore_eos=True``,
``min_tokens = max_tokens = n_out``, greedy): decode cost depends on the token count and the
context length, not on which tokens are produced.

The scheduler settings mirror MiniServe's (block size, max_num_seqs, token budget, chunked
prefill, KV memory fraction). Everything else is vLLM's default, including CUDA graphs; that
is recorded in run.json, never silently changed.

Batch sweep (``wave``): the wave's requests are added to ``llm.llm_engine`` and stepped to
completion (what ``LLM.generate`` does internally). Peak KV bytes = the most blocks in use right
after a scheduling decision (a probe wraps the scheduler's ``schedule``, the point where
MiniServe reads it too) times the bytes per block of this model; GPU memory is not reported,
because vLLM reserves it up front.

Timing: per-request ``RequestOutput.metrics`` (arrival, first scheduled, first token, finished;
seconds on ``time.time()``), converted to ms. Missing metrics are an error, not a fallback.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from miniserve.bench.records import Timing, WaveResult
from miniserve.bench.workloads import WorkItem
from miniserve.config import EngineConfig
from miniserve.kv_cache.cache_engine import bytes_per_block
from miniserve.models.args import ModelArgs
from miniserve.models.loader import DTYPES, read_hf_config, resolve_model_dir

logger = logging.getLogger(__name__)


def sampling_kwargs(n_out: int) -> dict[str, Any]:
    """vLLM SamplingParams that emit exactly ``n_out`` greedy tokens."""
    return {"temperature": 0.0, "max_tokens": n_out, "min_tokens": n_out, "ignore_eos": True}


def llm_kwargs(config: EngineConfig, model_dir: Path) -> dict[str, Any]:
    """``vllm.LLM`` arguments mirroring the MiniServe engine config."""
    s = config.scheduler
    kwargs: dict[str, Any] = {
        "model": str(model_dir),
        "tokenizer": str(model_dir),
        "dtype": config.dtype,
        "seed": config.seed,
        "gpu_memory_utilization": config.kv_fraction,
        "block_size": config.block_size,
        "max_num_seqs": s.max_num_seqs,
        "max_num_batched_tokens": s.max_num_batched_tokens,
        "enable_chunked_prefill": s.chunked_prefill,
    }
    if config.max_model_len is not None:
        kwargs["max_model_len"] = config.max_model_len
    return kwargs


def timing_from_output(output: Any, request_id: str, n_prompt: int, n_expected: int) -> Timing:
    m = output.metrics
    needed = ("arrival_time", "first_scheduled_time", "first_token_time", "finished_time")
    if m is None or any(getattr(m, k, None) is None for k in needed):
        raise RuntimeError("vLLM returned no per-request metrics; cannot time this request")
    n_out = len(output.outputs[0].token_ids)
    if n_out != n_expected:
        raise RuntimeError(f"{request_id}: vLLM produced {n_out} tokens, expected {n_expected}")
    return Timing(
        request_id=request_id,
        arrival=m.arrival_time * 1000.0,
        first_scheduled=m.first_scheduled_time * 1000.0,
        first_token=m.first_token_time * 1000.0,
        finish=m.finished_time * 1000.0,
        n_prompt=n_prompt,
        n_out=n_out,
    )


class VLLMRunner:
    system = "vllm"

    def __init__(self, config: EngineConfig) -> None:
        import vllm

        if not str(config.device).startswith("cuda"):
            raise ValueError("the vLLM cross-check runs on CUDA only")
        self.config = config
        self.model_dir: Path = resolve_model_dir(config.model, config.revision)
        self._vllm = vllm
        self.kwargs = llm_kwargs(config, self.model_dir)
        self.llm = vllm.LLM(**self.kwargs)
        self._count = 0
        args = ModelArgs.from_hf_config(read_hf_config(self.model_dir))
        self.kv_bytes_per_block = bytes_per_block(
            args, self.llm.llm_engine.cache_config.block_size, DTYPES[config.dtype])

    def meta(self) -> dict[str, Any]:
        cache = self.llm.llm_engine.cache_config
        return {
            "attention_backend": f"vllm_{_attention_backend_name(self.llm)}",
            "vllm_version": self._vllm.__version__,
            "num_blocks": cache.num_gpu_blocks,
            "vllm_kwargs": {k: v for k, v in self.kwargs.items()
                            if k not in ("model", "tokenizer")},
            "vllm_enforce_eager": bool(self.llm.llm_engine.model_config.enforce_eager),
        }

    @staticmethod
    def now() -> float:
        return time.time() * 1000.0  # the clock vLLM's request metrics use

    def _generate(self, items: list[WorkItem]) -> list[Timing]:
        prompts = [{"prompt_token_ids": list(w.prompt_ids)} for w in items]
        params = [self._vllm.SamplingParams(**sampling_kwargs(w.n_out)) for w in items]
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        timings = []
        for out, w in zip(outputs, items, strict=True):
            self._count += 1
            timings.append(timing_from_output(out, f"vllm-{self._count}", len(w.prompt_ids),
                                              w.n_out))
        return timings

    def one(self, w: WorkItem) -> Timing:
        return self._generate([w])[0]

    def batch(self, items: list[WorkItem]) -> list[Timing]:
        return self._generate(items)

    def wave(self, items: list[WorkItem]) -> WaveResult:
        """One batch-sweep wave (see the module docstring)."""
        engine = self.llm.llm_engine
        total = engine.cache_config.num_gpu_blocks
        schedulers = list(engine.scheduler)
        originals = [sch.schedule for sch in schedulers]
        peak = 0

        def probe(original):
            def schedule(*args, **kwargs):
                nonlocal peak
                result = original(*args, **kwargs)
                free = sum(sch.block_manager.get_num_free_gpu_blocks() for sch in schedulers)
                peak = max(peak, total - free)
                return result
            return schedule

        ids = []
        for sch, original in zip(schedulers, originals, strict=True):
            sch.schedule = probe(original)
        try:
            for w in items:
                self._count += 1
                rid = f"vllm-{self._count}"
                ids.append(rid)
                engine.add_request(rid, {"prompt_token_ids": list(w.prompt_ids)},
                                   self._vllm.SamplingParams(**sampling_kwargs(w.n_out)))
            finished = {}
            while engine.has_unfinished_requests():
                for out in engine.step():
                    if out.finished:
                        finished[out.request_id] = out
        finally:
            for sch, original in zip(schedulers, originals, strict=True):
                sch.schedule = original
        timings = [timing_from_output(finished[rid], rid, len(w.prompt_ids), w.n_out)
                   for rid, w in zip(ids, items, strict=True)]
        return WaveResult(timings, peak * self.kv_bytes_per_block, None)


def _attention_backend_name(llm: Any) -> str:
    """Best-effort introspection; 'unknown' is recorded as such, never guessed."""
    try:
        runner = llm.llm_engine.model_executor.driver_worker.model_runner
        return str(runner.attn_backend.get_name()).lower()
    except AttributeError:
        logger.warning("could not read vLLM's attention backend; see the job log")
        return "unknown"
