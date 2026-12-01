"""The same workload through Hugging Face ``transformers`` ``generate`` (the M1 HF baseline).

Forced decoding is emulated the way the vLLM cross-check does it: greedy generation of exactly
``n_out`` new tokens (``min_new_tokens = max_new_tokens = n_out``). Decode cost depends on the
number of tokens and the context length, not on which tokens are produced.

Latency mode only. ``generate`` has no continuous batching and cannot give each request in a
padded batch its own length, so a "throughput" number for it would measure padding, not
serving; the config rejects that combination.

Timing on the ``perf_counter`` clock (ms) with CUDA synchronised around the call. The first
token time comes from a streamer: ``generate`` calls ``put`` once with the prompt, then once per
new token, already copied to the CPU (so the GPU work for that token has finished).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import torch

from miniserve.bench.records import Timing
from miniserve.bench.workloads import WorkItem
from miniserve.config import EngineConfig
from miniserve.models.loader import DTYPES, resolve_model_dir

logger = logging.getLogger(__name__)

ATTN_IMPLEMENTATION = "sdpa"


class _FirstTokenTimer:
    """A ``transformers`` streamer that records when the first new token is available."""

    def __init__(self, now) -> None:
        self.now = now
        self.calls = 0
        self.first_token: float | None = None

    def put(self, value: Any) -> None:
        self.calls += 1
        if self.calls == 2:  # call 1 is the prompt
            self.first_token = self.now()

    def end(self) -> None:
        pass


class HFRunner:
    system = "hf"

    def __init__(self, config: EngineConfig) -> None:
        from transformers import AutoModelForCausalLM, GenerationConfig

        self.config = config
        self.model_dir: Path = resolve_model_dir(config.model, config.revision)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_dir, dtype=DTYPES[config.dtype], attn_implementation=ATTN_IMPLEMENTATION
        )
        self.model = model.to(config.device).eval()
        # Replace the checkpoint's generation defaults (Qwen's sets sampling and a repetition
        # penalty): the baseline is plain greedy decoding with no logits processors.
        eos = model.generation_config.eos_token_id
        self.model.generation_config = GenerationConfig(eos_token_id=eos, pad_token_id=(
            eos[0] if isinstance(eos, list) else eos))
        self._on_cuda = str(config.device).startswith("cuda")
        self._count = 0

    def meta(self) -> dict[str, Any]:
        import transformers

        return {
            "attention_backend": f"hf_{self.model.config._attn_implementation}",
            "transformers_version": transformers.__version__,
            "hf_generation": "greedy, min_new_tokens=max_new_tokens=n_out, no processors",
        }

    @staticmethod
    def now() -> float:
        return time.perf_counter() * 1000.0

    def _sync(self) -> None:
        if self._on_cuda:
            torch.cuda.synchronize()

    @torch.no_grad()
    def one(self, w: WorkItem) -> Timing:
        ids = torch.tensor([w.prompt_ids], device=self.config.device)
        timer = _FirstTokenTimer(self.now)
        self._sync()
        start = self.now()
        out = self.model.generate(
            ids, attention_mask=torch.ones_like(ids), do_sample=False,
            min_new_tokens=w.n_out, max_new_tokens=w.n_out, streamer=timer,
        )
        self._sync()
        finish = self.now()
        n_gen = out.shape[1] - ids.shape[1]
        if n_gen != w.n_out or timer.first_token is None:
            raise RuntimeError(f"{w.work_id}: generate produced {n_gen} tokens, "
                               f"expected {w.n_out}")
        self._count += 1
        return Timing(
            request_id=f"hf-{self._count}", arrival=start, first_scheduled=start,
            first_token=timer.first_token, finish=finish, n_prompt=len(w.prompt_ids), n_out=n_gen,
        )
