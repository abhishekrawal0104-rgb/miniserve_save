"""Request record and lifecycle (ARCHITECTURE §3).

Bookkeeping rule used everywhere: ``all_token_ids = prompt_ids + output_ids`` and
``num_computed_tokens`` counts the leading tokens whose K/V is in the cache. A step computes
``n <= num_remaining`` more tokens; when it reaches ``num_tokens`` the next token is sampled.
So a prefill turns into a decode (``num_remaining == 1``) by itself, and a preempted request
(``num_computed_tokens = 0``, outputs kept) simply re-prefills prompt + outputs (recompute).

Records hold token ids, counts and timestamps (ms), never text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from miniserve.sampling import SamplingParams


class RequestStatus(Enum):
    WAITING = "waiting"  # not running: new, or preempted (blocks freed, will recompute)
    PREFILLING = "prefilling"  # running; prompt (or recompute) not fully in the cache yet
    DECODING = "decoding"  # running; one new token per step
    FINISHED = "finished"


@dataclass(eq=False)
class Request:
    request_id: str
    prompt_ids: list[int]
    max_new_tokens: int
    client_id: str = "default"
    lang: str = "unknown"
    item_id: str | None = None
    forced_output_ids: list[int] | None = None
    sampling: SamplingParams = field(default_factory=SamplingParams)
    eos_token_ids: tuple[int, ...] = ()
    eew_in: float | None = None  # English-equivalent words of the prompt (ARCHITECTURE §8.2)
    eew_out: float | None = None

    status: RequestStatus = RequestStatus.WAITING
    output_ids: list[int] = field(default_factory=list)
    output_logprobs: list[float] = field(default_factory=list)  # forced decoding only
    num_computed_tokens: int = 0
    arrival_ts: float = 0.0
    arrival_seq: int = 0  # tie-breaker for equal arrival times, set by the scheduler
    first_scheduled_ts: float | None = None
    first_token_ts: float | None = None
    finish_ts: float | None = None
    finish_reason: str | None = None  # "length" | "eos" | "forced_done"
    num_preemptions: int = 0
    spec_proposed: int = 0
    spec_accepted: int = 0

    def __post_init__(self) -> None:
        if not self.prompt_ids:
            raise ValueError(f"request {self.request_id!r}: prompt must not be empty")
        if self.max_new_tokens < 1:
            raise ValueError(f"request {self.request_id!r}: max_new_tokens must be >= 1")
        if self.forced_output_ids is not None and len(self.forced_output_ids) > self.max_new_tokens:
            raise ValueError(
                f"request {self.request_id!r}: {len(self.forced_output_ids)} forced ids exceed "
                f"max_new_tokens={self.max_new_tokens}"
            )

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def num_remaining(self) -> int:
        """Tokens not yet in the KV cache (1 for a decode)."""
        return self.num_tokens - self.num_computed_tokens

    @property
    def max_computed_tokens(self) -> int:
        """Longest context this request can ever hold (the last token is never fed back)."""
        return len(self.prompt_ids) + self.max_new_tokens - 1
