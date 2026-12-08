"""Continuous-batching scheduler with chunked prefill (ARCHITECTURE §6.2, after Sarathi-Serve).

Each ``schedule()`` call builds one step under a token budget:

1. **Decodes first.** Every running decode gets one slot. If the KV pool is full, the policy's
   victim is preempted (blocks freed, back to WAITING, recompute later); the victim may be the
   request itself.
2. **Continue prefills** of running requests, each chunk ``min(remaining, budget left)``.
3. **Admit** WAITING requests in policy order while the budget, ``max_num_seqs`` and free
   blocks (with the watermark) allow. Admission stops at the first request that does not fit
   (strict order: later requests never jump ahead).

Because decodes are scheduled before prefill chunks, a long prompt can never stall the
requests already generating; it is split across steps instead.

``update()`` applies the executed step: advances ``num_computed_tokens``, appends sampled
tokens, checks stop conditions, frees finished requests and informs the policy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from miniserve.clock import Clock
from miniserve.config import SchedulerConfig
from miniserve.kv_cache.block_manager import BlockManager
from miniserve.sampling import SampleResult
from miniserve.scheduler.policies import Policy
from miniserve.scheduler.request import Request, RequestStatus

logger = logging.getLogger(__name__)


@dataclass
class ScheduledSeq:
    request: Request
    num_tokens: int
    is_prefill: bool  # False for a decode (one token of a DECODING request)


@dataclass
class SchedulerOutput:
    scheduled: list[ScheduledSeq] = field(default_factory=list)
    preempted: list[Request] = field(default_factory=list)

    @property
    def num_prefill_tokens(self) -> int:
        return sum(s.num_tokens for s in self.scheduled if s.is_prefill)

    @property
    def num_decode_tokens(self) -> int:
        return sum(s.num_tokens for s in self.scheduled if not s.is_prefill)

    @property
    def is_empty(self) -> bool:
        return not self.scheduled


class Scheduler:
    def __init__(
        self,
        config: SchedulerConfig,
        block_manager: BlockManager,
        policy: Policy,
        *,
        max_model_len: int,
        clock: Clock,
    ) -> None:
        self.config = config
        self.block_manager = block_manager
        self.policy = policy
        self.max_model_len = max_model_len
        self.clock = clock
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self._arrivals = 0

    # ------------------------------------------------------------------ intake

    def add(self, req: Request) -> None:
        """Validate and enqueue a new request. Requests that could never run are rejected."""
        self._check_feasible(req)
        req.status = RequestStatus.WAITING
        req.arrival_seq = self._arrivals
        self._arrivals += 1
        self.waiting.append(req)
        self.policy.on_arrival(req)

    def _check_feasible(self, req: Request) -> None:
        total = len(req.prompt_ids) + req.max_new_tokens
        if total > self.max_model_len:
            raise ValueError(
                f"request {req.request_id!r}: prompt + max_new_tokens = {total} exceeds "
                f"max_model_len={self.max_model_len}"
            )
        bm = self.block_manager
        need = bm.blocks_needed(req.max_computed_tokens)
        if need > bm.num_blocks - bm.watermark_blocks:
            raise ValueError(
                f"request {req.request_id!r} needs up to {need} KV blocks and would never fit "
                f"in a pool of {bm.num_blocks} (watermark {bm.watermark_blocks})"
            )
        if not self.config.chunked_prefill and req.max_computed_tokens > (
            self.config.max_num_batched_tokens
        ):
            raise ValueError(
                f"request {req.request_id!r}: with chunked_prefill off, a (re)prefill of up to "
                f"{req.max_computed_tokens} tokens must fit max_num_batched_tokens="
                f"{self.config.max_num_batched_tokens}"
            )

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    # ------------------------------------------------------------------ scheduling

    def schedule(self) -> SchedulerOutput:
        out = SchedulerOutput()

        for req in self.policy.order_running(self.running):  # 1. decodes first
            if req.status is RequestStatus.DECODING and req in self.running:
                if self._reserve(req, 1, out):
                    out.scheduled.append(ScheduledSeq(req, 1, is_prefill=False))

        for req in self.policy.order_running(self.running):  # 2. continue prefills
            budget = self._budget_left(out)
            if budget == 0:
                break
            if req.status is RequestStatus.PREFILLING and req in self.running:
                n = min(req.num_remaining, budget)
                if self._reserve(req, n, out):
                    out.scheduled.append(ScheduledSeq(req, n, is_prefill=True))

        just_preempted = {id(r) for r in out.preempted}  # 3. admit waiting requests
        for req in self.policy.order_waiting(self.waiting):
            budget = self._budget_left(out)
            if budget == 0 or len(self.running) >= self.config.max_num_seqs:
                break
            if id(req) in just_preempted:
                continue
            n = min(req.num_remaining, budget)
            if not self.config.chunked_prefill and n < req.num_remaining:
                break
            if not self.block_manager.can_allocate(req.request_id, n):
                break
            self.block_manager.allocate(req.request_id, n)
            self.waiting.remove(req)
            self.running.append(req)
            req.status = RequestStatus.PREFILLING
            if req.first_scheduled_ts is None:
                req.first_scheduled_ts = self.clock.now()
            out.scheduled.append(ScheduledSeq(req, n, is_prefill=True))
        return out

    def _budget_left(self, out: SchedulerOutput) -> int:
        used = out.num_prefill_tokens + out.num_decode_tokens
        return self.config.max_num_batched_tokens - used

    def _reserve(self, req: Request, n: int, out: SchedulerOutput) -> bool:
        """Get ``n`` more slots for a running request, preempting victims if needed.

        Returns False if ``req`` itself was chosen as the victim.
        """
        while not self.block_manager.append_slots(req.request_id, n):
            victim = self.policy.select_victim(self.running)
            self._preempt(victim, out)
            if victim is req:
                return False
        return True

    def _preempt(self, victim: Request, out: SchedulerOutput) -> None:
        out.scheduled = [s for s in out.scheduled if s.request is not victim]
        self.block_manager.free(victim.request_id)
        self.running.remove(victim)
        self.waiting.append(victim)
        victim.status = RequestStatus.WAITING
        victim.num_computed_tokens = 0
        victim.num_preemptions += 1
        out.preempted.append(victim)
        logger.debug("preempted %s (%d tokens to recompute)", victim.request_id, victim.num_tokens)

    # ------------------------------------------------------------------ results

    def update(self, out: SchedulerOutput, samples: dict[str, SampleResult]) -> list[Request]:
        """Apply an executed step; ``samples`` has one entry per request that completed."""
        now = self.clock.now()
        finished = []
        for s in out.scheduled:
            req = s.request
            req.num_computed_tokens += s.num_tokens
            self.policy.on_tokens_processed(
                req, s.num_tokens if s.is_prefill else 0, 0 if s.is_prefill else s.num_tokens
            )
            if req.num_computed_tokens < req.num_tokens:
                continue  # mid-prefill: no token this step
            token, logprob = samples[req.request_id]
            req.output_ids.append(token)
            if logprob is not None:
                req.output_logprobs.append(logprob)
            if req.first_token_ts is None:
                req.first_token_ts = now
            req.status = RequestStatus.DECODING
            reason = _stop_reason(req, token)
            if reason is not None:
                self._finish(req, reason, now)
                finished.append(req)
        return finished

    def _finish(self, req: Request, reason: str, now: float) -> None:
        req.status = RequestStatus.FINISHED
        req.finish_reason = reason
        req.finish_ts = now
        self.block_manager.free(req.request_id)
        self.running.remove(req)


def _stop_reason(req: Request, token: int) -> str | None:
    if req.forced_output_ids is not None:  # EOS is ignored under forced decoding
        return "forced_done" if len(req.output_ids) == len(req.forced_output_ids) else None
    if token in req.eos_token_ids:
        return "eos"
    if len(req.output_ids) >= req.max_new_tokens:
        return "length"
    return None
