"""The same workload through Hugging Face ``transformers`` ``generate`` (the M1 HF baseline).

Forced decoding is emulated the way the vLLM cross-check does it: greedy generation of exactly
``n_out`` new tokens (``min_new_tokens = max_new_tokens = n_out``). Decode cost depends on the
number of tokens and the context length, not on which tokens are produced.

Latency mode, and the batch sweep (``wave``). ``generate`` has no continuous batching, so the
"everything at once" throughput mode is rejected by the config. In the batch sweep a wave of B
requests is one left-padded ``generate`` call that runs until the longest forced output in the
wave is done (HF static batching); each request counts as finished at the step that produced
its own last token, and the KV cache at the end of the call (padding included) is its peak.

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

from miniserve.bench.records import Timing, WaveResult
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


class _StepTimer:
    """A streamer that records when each generation step's tokens are available."""

    def __init__(self, now) -> None:
        self.now = now
        self.calls = 0
        self.step_times: list[float] = []

    def put(self, value: Any) -> None:
        self.calls += 1
        if self.calls > 1:  # call 1 is the prompt
            self.step_times.append(self.now())

    def end(self) -> None:
        pass


def cache_nbytes(cache: Any) -> int:
    """Bytes held by a ``generate`` KV cache, across the layouts transformers has used."""
    if hasattr(cache, "layers"):  # Cache objects, transformers >= 4.56
        tensors = [t for layer in cache.layers for t in (layer.keys, layer.values)]
    elif hasattr(cache, "key_cache"):  # DynamicCache before 4.56
        tensors = [*cache.key_cache, *cache.value_cache]
    elif isinstance(cache, (tuple, list)):  # legacy tuple of (key, value) per layer
        tensors = [t for layer in cache for t in layer[:2]]
    else:
        raise TypeError(f"cannot size a KV cache of type {type(cache).__name__}")
    return sum(t.numel() * t.element_size() for t in tensors if t is not None)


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

    @torch.no_grad()
    def wave(self, items: list[WorkItem]) -> WaveResult:
        """One left-padded ``generate`` call for the whole wave (see the module docstring)."""
        pad = self.model.generation_config.pad_token_id
        longest = max(len(w.prompt_ids) for w in items)
        steps = max(w.n_out for w in items)
        ids = [[pad] * (longest - len(w.prompt_ids)) + list(w.prompt_ids) for w in items]
        mask = [[0] * (longest - len(w.prompt_ids)) + [1] * len(w.prompt_ids) for w in items]
        device = self.config.device
        timer = _StepTimer(self.now)
        if self._on_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        self._sync()
        start = self.now()
        out = self.model.generate(
            torch.tensor(ids, device=device), attention_mask=torch.tensor(mask, device=device),
            do_sample=False, min_new_tokens=steps, max_new_tokens=steps, streamer=timer,
            return_dict_in_generate=True,
        )
        self._sync()
        n_gen = out.sequences.shape[1] - longest
        if n_gen != steps or len(timer.step_times) != steps:
            raise RuntimeError(f"generate produced {n_gen} tokens in {len(timer.step_times)} "
                               f"steps, expected {steps}")
        gpu = torch.cuda.max_memory_allocated(device) if self._on_cuda else None
        timings = []
        for w in items:
            self._count += 1
            timings.append(Timing(
                request_id=f"hf-{self._count}", arrival=start, first_scheduled=start,
                first_token=timer.step_times[0], finish=timer.step_times[w.n_out - 1],
                n_prompt=len(w.prompt_ids), n_out=w.n_out,
            ))
        return WaveResult(timings, cache_nbytes(out.past_key_values), gpu)
