"""LLMEngine: add requests, then call step() until done (ARCHITECTURE §2).

One ``step()`` = schedule (decodes first, prefill chunks under the token budget) -> run the
model on the flattened batch -> sample -> update request state. Timestamps come from an
injectable clock in milliseconds:

- ``arrival_ts``: when ``add_request`` was called;
- ``first_scheduled_ts``: the start of the first step that included the request;
- ``first_token_ts``: the end of the step that produced the first output token (TTFT is
  ``first_token_ts - arrival_ts``);
- ``finish_ts``: the end of the step that produced the last token.

Step ends are read after sampling, which copies tokens to the CPU and therefore waits for the
GPU, so the times include the step's GPU work.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import torch

from miniserve.attention.batched import PagedBatchedBackend
from miniserve.attention.reference import PagedReferenceBackend
from miniserve.clock import Clock, RealClock
from miniserve.config import EngineConfig
from miniserve.kv_cache.block_manager import BlockManager
from miniserve.kv_cache.cache_engine import (
    CacheEngine,
    bytes_per_block,
    num_blocks_for_budget,
    profile_num_blocks,
)
from miniserve.model_runner import ModelRunner
from miniserve.models.llama_like import LlamaLikeModel
from miniserve.models.loader import DTYPES, load_model, resolve_model_dir
from miniserve.sampling import Sampler, SamplingParams
from miniserve.scheduler.policies import make_policy
from miniserve.scheduler.request import Request
from miniserve.scheduler.scheduler import Scheduler, SchedulerOutput
from miniserve.utils.runs import JsonlWriter

logger = logging.getLogger(__name__)

# config.attention_backend -> the paged backend class (each reports its own ``name``)
_BACKENDS = {"reference": PagedReferenceBackend, "paged_batched": PagedBatchedBackend}


class LLMEngine:
    def __init__(
        self,
        model: LlamaLikeModel,
        config: EngineConfig,
        *,
        num_blocks: int,
        clock: Clock | None = None,
        step_trace: JsonlWriter | None = None,
    ) -> None:
        if config.attention_backend not in _BACKENDS:
            raise NotImplementedError(
                f"attention_backend {config.attention_backend!r} is not implemented yet; "
                f"available: {sorted(_BACKENDS)}"
            )
        dtype = DTYPES[config.dtype]
        model_dtype = next(model.parameters()).dtype
        if model_dtype != dtype:
            raise ValueError(f"model is {model_dtype} but config.dtype is {config.dtype}")

        self.config = config
        self.model = model
        self.num_blocks = num_blocks
        self.clock = clock or RealClock()
        self.step_trace = step_trace
        self.cache = CacheEngine(model.args, num_blocks, config.block_size, dtype, config.device)
        if config.attention_backend == "paged_batched":
            self.backend = PagedBatchedBackend(self.cache, kernel=config.attention_kernel)
        else:
            self.backend = _BACKENDS[config.attention_backend](self.cache)
        model.set_attention_backend(self.backend)
        self.block_manager = BlockManager(
            num_blocks, config.block_size, config.scheduler.watermark
        )
        self.scheduler = Scheduler(
            config.scheduler,
            self.block_manager,
            make_policy(config.scheduler.policy),
            max_model_len=config.max_model_len or model.args.max_position_embeddings,
            clock=self.clock,
        )
        self.runner = ModelRunner(model, self.block_manager, config.device)
        self.sampler = Sampler()
        self.model_dir: Path | None = None  # set by from_config (for the tokenizer)
        self._on_cuda = str(config.device).startswith("cuda")
        self._num_requests = 0
        self._num_steps = 0
        self.kv_bytes_per_block = bytes_per_block(model.args, config.block_size, dtype)
        self._peak_used_blocks = 0

    @property
    def peak_kv_bytes(self) -> int:
        """Most KV-cache bytes allocated to requests at once since the last reset: blocks in
        use right after a scheduling decision (when they peak), times the bytes per block."""
        return self._peak_used_blocks * self.kv_bytes_per_block

    def reset_kv_peak(self) -> None:
        self._peak_used_blocks = self._used_blocks()

    def _used_blocks(self) -> int:
        return self.num_blocks - self.block_manager.num_free_blocks()

    @property
    def attention_backend(self) -> str:
        """The backend actually used, for run.json."""
        return self.backend.name

    @classmethod
    def from_config(
        cls,
        config: EngineConfig,
        *,
        clock: Clock | None = None,
        step_trace: JsonlWriter | None = None,
    ) -> LLMEngine:
        """Load the model and size the KV pool (§5.3): explicit budget, else GPU profiling."""
        dtype = DTYPES[config.dtype]
        model_dir = resolve_model_dir(config.model, config.revision)
        model = load_model(model_dir, dtype=dtype, device=config.device).eval()
        per_block = bytes_per_block(model.args, config.block_size, dtype)
        if config.kv_budget_bytes is not None:
            num_blocks = num_blocks_for_budget(config.kv_budget_bytes, per_block)
        elif config.device.startswith("cuda"):
            num_blocks = profile_num_blocks(
                model,
                block_size=config.block_size,
                max_num_batched_tokens=config.scheduler.max_num_batched_tokens,
                kv_fraction=config.kv_fraction,
                device=config.device,
            )
        else:
            raise ValueError("on CPU set kv_budget_bytes: there is no GPU memory to profile")
        engine = cls(model, config, num_blocks=num_blocks, clock=clock, step_trace=step_trace)
        engine.model_dir = model_dir
        return engine

    # ------------------------------------------------------------------ requests

    def add_request(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int | None = None,
        sampling: SamplingParams | None = None,
        forced_output_ids: Sequence[int] | None = None,
        eos_token_ids: Sequence[int] = (),
        request_id: str | None = None,
        client_id: str = "default",
        lang: str = "unknown",
        item_id: str | None = None,
        eew_in: float | None = None,
        eew_out: float | None = None,
        arrival_ts: float | None = None,
    ) -> Request:
        """Queue a request. ``arrival_ts`` (clock ms) defaults to now; online workloads pass
        the scheduled arrival time so queueing delay is not under-counted."""
        forced = list(forced_output_ids) if forced_output_ids is not None else None
        if max_new_tokens is None:
            if forced is None:
                raise ValueError("max_new_tokens is required unless forced_output_ids is given")
            max_new_tokens = len(forced)
        req = Request(
            request_id=request_id or f"req-{self._num_requests}",
            prompt_ids=list(prompt_ids),
            max_new_tokens=max_new_tokens,
            client_id=client_id,
            lang=lang,
            item_id=item_id,
            forced_output_ids=forced,
            sampling=sampling or SamplingParams(),
            eos_token_ids=tuple(eos_token_ids),
            eew_in=eew_in,
            eew_out=eew_out,
            arrival_ts=self.clock.now() if arrival_ts is None else arrival_ts,
        )
        self.scheduler.add(req)
        self._num_requests += 1
        return req

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    # ------------------------------------------------------------------ stepping

    def step(self) -> list[Request]:
        """Run one scheduling step; returns the requests that finished in it."""
        start = self.clock.now()
        out = self.scheduler.schedule()
        self._peak_used_blocks = max(self._peak_used_blocks, self._used_blocks())
        if out.is_empty:
            if self.has_unfinished():
                raise RuntimeError("scheduler made no progress although requests are pending")
            return []
        logits, needs_token = self.runner.execute(out)
        samples = self.sampler.sample(logits, needs_token) if logits is not None else {}
        if self._on_cuda:
            torch.cuda.synchronize()  # timestamps below must include this step's GPU work
        finished = self.scheduler.update(out, samples)
        for req in finished:
            self.sampler.release(req.request_id)
        end = self.clock.now()
        if self.step_trace is not None:
            self.step_trace.write(self._trace_row(out, start, end, len(finished)))
        self._num_steps += 1
        return finished

    def run_until_complete(self) -> list[Request]:
        finished: list[Request] = []
        while self.has_unfinished():
            finished.extend(self.step())
        return finished

    def _trace_row(self, out: SchedulerOutput, start: float, end: float, n_finished: int) -> dict:
        decodes = [s for s in out.scheduled if not s.is_prefill]
        return {
            "step": self._num_steps,
            "start_ms": start,
            "end_ms": end,
            "step_ms": end - start,
            "num_prefill_tokens": out.num_prefill_tokens,
            "num_decode_tokens": out.num_decode_tokens,
            "num_prefill_seqs": len(out.scheduled) - len(decodes),
            "num_decode_seqs": len(decodes),
            # context each decode attends to (incl. its new token): the simulator's d-term (§10)
            "decode_context_tokens": sum(s.request.num_computed_tokens for s in decodes),
            "num_running": len(self.scheduler.running),
            "num_waiting": len(self.scheduler.waiting),
            "num_preempted": len(out.preempted),
            "num_finished": n_finished,
            "num_free_blocks": self.block_manager.num_free_blocks(),
        }

