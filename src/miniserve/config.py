"""Engine configuration: dataclasses plus strict YAML loading.

One ``EngineConfig`` describes a whole engine instance; scheduler, speculative decoding and
quantization settings are nested inside it so a single YAML file fully specifies a run
(docs/DECISIONS.md, 2026-12-01).

Validation is strict on purpose (CLAUDE.md, "no silent fallbacks"): an unknown key, a wrong
type or an out-of-range value raises ``ConfigError`` naming the full dotted path, for example
``scheduler.max_num_seqs``. A typo in a YAML file must never quietly measure the default.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar, get_args, get_origin

import yaml

T = TypeVar("T")

Dtype = Literal["float32", "float16", "bfloat16"]
AttentionBackendName = Literal["reference", "paged_batched", "triton"]
AttentionKernel = Literal["default", "efficient"]  # paged_batched only: SDPA kernel choice
PolicyName = Literal["fcfs", "sjf_tokens", "vtc_token", "cf_vtc"]  # ARCHITECTURE §6.4
PreemptionMode = Literal["recompute"]  # swap is out of scope (ARCHITECTURE §6.1)
QuantMethod = Literal["none", "int8", "int4_library"]  # ARCHITECTURE §7.3


class ConfigError(ValueError):
    """Raised for unknown keys, wrong types or invalid values in a configuration."""


def _require(ok: bool, where: str, message: str) -> None:
    if not ok:
        raise ConfigError(f"{where}: {message}")


@dataclass
class SchedulerConfig:
    """Scheduler knobs from ARCHITECTURE §6.1."""

    max_num_seqs: int = 64
    max_num_batched_tokens: int = 512  # token budget per step (decodes + prefill chunks)
    chunked_prefill: bool = True
    policy: PolicyName = "fcfs"
    preemption: PreemptionMode = "recompute"
    watermark: float = 0.01  # fraction of KV blocks kept free to avoid thrashing

    def __post_init__(self) -> None:
        self.validate()

    def validate(self, prefix: str = "") -> None:
        _require(self.max_num_seqs >= 1, f"{prefix}max_num_seqs", "must be >= 1")
        _require(
            self.max_num_batched_tokens >= self.max_num_seqs,
            f"{prefix}max_num_batched_tokens",
            f"must be >= max_num_seqs ({self.max_num_seqs}) so every running sequence can "
            "decode one token per step",
        )
        _require(0.0 <= self.watermark < 1.0, f"{prefix}watermark", "must be in [0, 1)")
        _check_literal(self.policy, PolicyName, f"{prefix}policy")
        _check_literal(self.preemption, PreemptionMode, f"{prefix}preemption")


@dataclass
class SpecConfig:
    """Speculative decoding (ARCHITECTURE §7.2). The draft must share the target's tokenizer."""

    enabled: bool = False
    draft_model: str | None = None
    draft_revision: str | None = None
    num_speculative_tokens: int = 4  # k

    def __post_init__(self) -> None:
        self.validate()

    def validate(self, prefix: str = "") -> None:
        _require(
            self.num_speculative_tokens >= 1, f"{prefix}num_speculative_tokens", "must be >= 1"
        )
        if self.enabled:
            _require(
                bool(self.draft_model), f"{prefix}draft_model", "required when enabled is true"
            )


@dataclass
class QuantConfig:
    """Weight quantization (ARCHITECTURE §7.3). ``int4_library`` is quality comparison only."""

    method: QuantMethod = "none"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self, prefix: str = "") -> None:
        _check_literal(self.method, QuantMethod, f"{prefix}method")


@dataclass
class EngineConfig:
    """Everything needed to build one engine instance."""

    model: str  # Hugging Face id or local path
    revision: str | None = None  # pinned commit; required for GPU runs from P1 on
    dtype: Dtype = "float16"
    device: str = "cuda"
    block_size: int = 16  # tokens per KV block, B in ARCHITECTURE §5.1
    kv_fraction: float = 0.9  # share of free GPU memory given to the KV pool (§5.3)
    kv_budget_bytes: int | None = None  # explicit KV budget for capacity experiments (§5.3)
    attention_backend: AttentionBackendName = "reference"
    # "default": PyTorch picks the SDPA kernel; "efficient": force the memory-efficient kernel
    # (K/V expanded to the query heads; CUDA only, an error elsewhere). paged_batched only.
    attention_kernel: AttentionKernel = "default"
    seed: int = 0
    max_model_len: int | None = None
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    spec: SpecConfig = field(default_factory=SpecConfig)
    quant: QuantConfig = field(default_factory=QuantConfig)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self, prefix: str = "") -> None:
        _require(bool(self.model), f"{prefix}model", "must be a non-empty string")
        _check_literal(self.dtype, Dtype, f"{prefix}dtype")
        _check_literal(self.attention_backend, AttentionBackendName, f"{prefix}attention_backend")
        _check_literal(self.attention_kernel, AttentionKernel, f"{prefix}attention_kernel")
        _require(self.attention_kernel == "default" or self.attention_backend == "paged_batched",
                 f"{prefix}attention_kernel",
                 "only attention_backend 'paged_batched' has a kernel choice")
        _require(
            self.device == "cpu" or self.device == "cuda" or self.device.startswith("cuda:"),
            f"{prefix}device",
            f"expected 'cpu', 'cuda' or 'cuda:<n>', got {self.device!r}",
        )
        _require(self.block_size >= 1, f"{prefix}block_size", "must be >= 1")
        _require(0.0 < self.kv_fraction <= 1.0, f"{prefix}kv_fraction", "must be in (0, 1]")
        if self.kv_budget_bytes is not None:
            _require(self.kv_budget_bytes > 0, f"{prefix}kv_budget_bytes", "must be > 0")
        if self.max_model_len is not None:
            _require(self.max_model_len >= 1, f"{prefix}max_model_len", "must be >= 1")
        self.scheduler.validate(f"{prefix}scheduler.")
        self.spec.validate(f"{prefix}spec.")
        self.quant.validate(f"{prefix}quant.")


# --------------------------------------------------------------------------- dict <-> dataclass


def _check_literal(value: Any, literal_type: Any, where: str) -> None:
    allowed = get_args(literal_type)
    _require(value in allowed, where, f"expected one of {list(allowed)}, got {value!r}")


def _convert(value: Any, tp: Any, where: str) -> Any:
    """Check ``value`` against the annotation ``tp`` and return it (int -> float allowed)."""
    origin = get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        options = get_args(tp)
        if value is None:
            _require(type(None) in options, where, "must not be null")
            return None
        non_none = [o for o in options if o is not type(None)]
        _require(len(non_none) == 1, where, f"unsupported union annotation {tp}")
        return _convert(value, non_none[0], where)
    if origin is Literal:
        _check_literal(value, tp, where)
        return value
    if origin is list:
        _require(isinstance(value, list), where, f"expected a list, got {type(value).__name__}")
        (item_tp,) = get_args(tp)
        return [_convert(v, item_tp, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        ok = isinstance(value, Mapping)
        _require(ok, where, f"expected a mapping, got {type(value).__name__}")
        key_tp, val_tp = get_args(tp)
        _require(key_tp is str, where, "only str keys are supported")
        out = {}
        for k, v in value.items():
            _require(isinstance(k, str), where, f"key {k!r} must be a string")
            out[k] = _convert(v, val_tp, f"{where}.{k}")
        return out
    if dataclasses.is_dataclass(tp):
        return _from_dict(tp, value, f"{where}.")
    if tp is bool:
        _require(isinstance(value, bool), where, f"expected bool, got {type(value).__name__}")
        return value
    if tp is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
        _require(ok, where, f"expected int, got {type(value).__name__}")
        return value
    if tp is float:
        ok = isinstance(value, int | float) and not isinstance(value, bool)
        _require(ok, where, f"expected float, got {type(value).__name__}")
        return float(value)
    if tp is str:
        _require(isinstance(value, str), where, f"expected str, got {type(value).__name__}")
        return value
    raise ConfigError(f"{where}: unsupported annotation {tp}")


def _from_dict(cls: type[T], data: Any, prefix: str) -> T:
    where = prefix.rstrip(".") or cls.__name__
    _require(isinstance(data, Mapping), where, f"expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]

    unknown = sorted(set(data) - set(fields))
    if unknown:
        names = ", ".join(f"{prefix}{k}" for k in unknown)
        raise ConfigError(f"unknown key(s): {names}; allowed: {sorted(fields)}")

    kwargs: dict[str, Any] = {}
    for name, f in fields.items():
        if name in data:
            kwargs[name] = _convert(data[name], hints[name], f"{prefix}{name}")
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ConfigError(f"{prefix}{name}: required key is missing")

    instance = cls.__new__(cls)  # build without __post_init__, then validate with full paths
    for name, f in fields.items():
        if name in kwargs:
            value = kwargs[name]
        elif f.default is not dataclasses.MISSING:
            value = f.default
        else:
            value = f.default_factory()  # type: ignore[misc]
        setattr(instance, name, value)
    instance.validate(prefix)  # type: ignore[attr-defined]
    return instance


def from_dict(cls: type[T], data: Mapping[str, Any]) -> T:
    """Build config dataclass ``cls`` from a plain mapping, validating strictly."""
    return _from_dict(cls, data, "")


def to_dict(cfg: Any) -> dict[str, Any]:
    """Convert a config dataclass (nested) into plain dicts of YAML-safe values."""
    if not dataclasses.is_dataclass(cfg) or isinstance(cfg, type):
        raise TypeError(f"expected a config dataclass instance, got {type(cfg).__name__}")
    return dataclasses.asdict(cfg)


def load_yaml(path: str | Path, cls: type[T]) -> T:
    """Load and validate a YAML config file into ``cls``."""
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    return from_dict(cls, data)


def save_yaml(cfg: Any, path: str | Path) -> None:
    """Write a config dataclass (or a plain mapping) to YAML, keeping field order."""
    data = to_dict(cfg) if dataclasses.is_dataclass(cfg) else dict(cfg)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
