"""Experiment configuration (configs/experiments/*.yaml), validated as strictly as the engine's.

Every benchmark repeats at least 3 times (CLAUDE.md), so ``repeats < 3`` is an error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from miniserve.bench.data import SOURCES
from miniserve.config import ConfigError, EngineConfig

Mode = Literal["latency", "throughput", "online", "batch"]
_MODES = ("latency", "throughput", "online", "batch")


def _require(ok: bool, where: str, message: str) -> None:
    if not ok:
        raise ConfigError(f"{where}: {message}")


@dataclass
class DataConfig:
    source: str
    split: str
    langs: list[str]
    n_docs: int
    p: int = 3  # prompt sentences per document
    q: int = 2  # forced output sentences per document
    normalization: Literal["NFC", "none"] = "NFC"  # Unicode form applied to every text

    def validate(self, prefix: str = "") -> None:
        _require(self.source in SOURCES, f"{prefix}source", f"expected one of {sorted(SOURCES)}")
        _require(bool(self.langs), f"{prefix}langs", "must not be empty")
        _require(self.n_docs >= 1, f"{prefix}n_docs", "must be >= 1")
        _require(self.p >= 1 and self.q >= 1, f"{prefix}p", "p and q must be >= 1")


@dataclass
class OnlineConfig:
    rate_per_s: float = 1.0
    n_requests: int = 100
    clients_per_lang: int = 10
    mix: dict[str, float] = field(default_factory=dict)  # lang -> share; empty = uniform

    def validate(self, prefix: str = "") -> None:
        _require(self.rate_per_s > 0, f"{prefix}rate_per_s", "must be > 0")
        _require(self.n_requests >= 1, f"{prefix}n_requests", "must be >= 1")
        _require(self.clients_per_lang >= 1, f"{prefix}clients_per_lang", "must be >= 1")
        _require(all(v > 0 for v in self.mix.values()), f"{prefix}mix", "shares must be > 0")


@dataclass
class WorkloadConfig:
    modes: list[str] = field(default_factory=lambda: ["latency", "throughput"])
    repeats: int = 3
    warmup: int = 5  # requests run before measuring, not recorded
    seed: int = 0
    batch_sizes: list[int] = field(default_factory=list)  # batch mode: wave sizes
    online: OnlineConfig = field(default_factory=OnlineConfig)

    def validate(self, prefix: str = "") -> None:
        bad = [m for m in self.modes if m not in _MODES]
        _require(bool(self.modes) and not bad, f"{prefix}modes", f"expected a subset of {_MODES}")
        _require(self.repeats >= 3, f"{prefix}repeats", "every benchmark repeats at least 3 times")
        _require(self.warmup >= 0, f"{prefix}warmup", "must be >= 0")
        if "batch" in self.modes:
            sizes = self.batch_sizes
            _require(bool(sizes) and all(b >= 1 for b in sizes) and len(set(sizes)) == len(sizes),
                     f"{prefix}batch_sizes", "batch mode needs distinct batch sizes >= 1")
        self.online.validate(f"{prefix}online.")


@dataclass
class ExperimentConfig:
    name: str
    engine: EngineConfig
    data: DataConfig
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    system: Literal["miniserve", "hf", "vllm"] = "miniserve"

    def validate(self, prefix: str = "") -> None:
        _require(bool(self.name), f"{prefix}name", "must not be empty")
        modes = set(self.workload.modes)
        _require(self.system == "miniserve" or "online" not in modes, f"{prefix}workload.modes",
                 f"online mode runs on MiniServe only, not {self.system}")
        _require(self.system != "hf" or "throughput" not in modes, f"{prefix}workload.modes",
                 "HF generate has no continuous batching: use latency or batch mode")
        if "batch" in modes:
            sizes = self.workload.batch_sizes
            _require(all(self.data.n_docs % b == 0 for b in sizes), f"{prefix}data.n_docs",
                     f"every batch size {sizes} must divide n_docs ({self.data.n_docs}) so "
                     "every wave has exactly B requests")
            limit = self.engine.scheduler.max_num_seqs
            _require(self.system == "hf" or max(sizes, default=0) <= limit,
                     f"{prefix}workload.batch_sizes",
                     f"a batch size above max_num_seqs ({limit}) would not run as one batch")
        self.engine.validate(f"{prefix}engine.")
        self.data.validate(f"{prefix}data.")
        self.workload.validate(f"{prefix}workload.")
