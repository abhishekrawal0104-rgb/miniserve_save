"""Choosing the next token: greedy, seeded temperature/top-p, and forced decoding (§7.1).

Forced decoding: the request carries ``forced_output_ids``. The model still runs normally; the
sampler returns the next forced id and its log-probability under the model, instead of a
sampled token. Decode work then depends only on tokenization, and the log-probs give NLL for
the quantization study.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from miniserve.scheduler.request import Request


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.0  # 0 means greedy
    top_p: float = 1.0
    seed: int | None = None  # per-request generator seed (temperature > 0 only)

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0.0


# request_id -> (token id, log-prob of that token or None)
SampleResult = tuple[int, float | None]


class Sampler:
    def __init__(self) -> None:
        self._generators: dict[str, torch.Generator] = {}

    def sample(self, logits: torch.Tensor, requests: list[Request]) -> dict[str, SampleResult]:
        """One next token per row of ``logits`` [N, vocab]; row i belongs to requests[i]."""
        if logits.shape[0] != len(requests):
            raise ValueError("one logits row per request is required")
        results: dict[str, SampleResult] = {}
        greedy_ids = logits.argmax(dim=-1).tolist()
        for i, req in enumerate(requests):
            if req.forced_output_ids is not None:
                results[req.request_id] = self._forced(logits[i], req)
            elif req.sampling.greedy:
                results[req.request_id] = (greedy_ids[i], None)
            else:
                results[req.request_id] = (self._sample_one(logits[i], req), None)
        return results

    def release(self, request_id: str) -> None:
        self._generators.pop(request_id, None)

    def _forced(self, row: torch.Tensor, req: Request) -> SampleResult:
        token = req.forced_output_ids[len(req.output_ids)]  # type: ignore[index]
        logprob = torch.log_softmax(row.float(), dim=-1)[token].item()
        return token, logprob

    def _sample_one(self, row: torch.Tensor, req: Request) -> int:
        params = req.sampling
        probs = torch.softmax(row.float() / params.temperature, dim=-1)
        if params.top_p < 1.0:
            probs = _top_p_filter(probs, params.top_p)
        return int(torch.multinomial(probs, 1, generator=self._generator(req, row.device)))

    def _generator(self, req: Request, device: torch.device) -> torch.Generator:
        gen = self._generators.get(req.request_id)
        if gen is None:
            gen = torch.Generator(device=device)
            if req.sampling.seed is not None:
                gen.manual_seed(req.sampling.seed)
            else:
                gen.seed()
            self._generators[req.request_id] = gen
        return gen


def _top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Keep the smallest set of most likely tokens whose mass reaches top_p (at least one)."""
    sorted_probs, order = probs.sort(descending=True)
    mass_before = sorted_probs.cumsum(-1) - sorted_probs
    sorted_probs[mass_before >= top_p] = 0.0  # the first token always has mass_before = 0
    kept = torch.zeros_like(probs).scatter(-1, order, sorted_probs)
    return kept / kept.sum()
