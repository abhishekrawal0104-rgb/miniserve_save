"""Model hyper-parameters parsed from a Hugging Face ``config.json`` dict.

Reads the dict directly (no ``transformers`` import), so the engine does not depend on
``transformers`` at serve time. Two RoPE layouts exist in the wild:

- old (most Hub checkpoints, e.g. Qwen2.5, Llama 3.2): top-level ``rope_theta`` and an optional
  ``rope_scaling`` dict;
- new (``transformers`` v5 ``save_pretrained``): a ``rope_parameters`` dict holding
  ``rope_theta`` and the scaling keys.

Anything the decoder does not implement raises ``UnsupportedModelError`` instead of being
ignored (CLAUDE.md, "no silent fallbacks").
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

RopeType = Literal["default", "llama3"]

# Which linear layers carry a bias, per architecture.
# Qwen2 hard-codes bias on q/k/v (never on o_proj or the MLP); Llama reads two config flags.
_SUPPORTED_ARCHS = ("LlamaForCausalLM", "Qwen2ForCausalLM")
_LLAMA3_KEYS = ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings")
_DEFAULT_ROPE_THETA = 10000.0  # transformers' default when a config omits rope_theta


class UnsupportedModelError(ValueError):
    """The checkpoint uses an architecture or feature MiniServe does not implement."""


@dataclass(frozen=True)
class RopeArgs:
    rope_type: RopeType
    theta: float
    factor: float | None = None
    low_freq_factor: float | None = None
    high_freq_factor: float | None = None
    original_max_position_embeddings: int | None = None


@dataclass(frozen=True)
class ModelArgs:
    architecture: str
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    max_position_embeddings: int
    rope: RopeArgs
    qkv_bias: bool
    o_bias: bool
    mlp_bias: bool
    tie_word_embeddings: bool

    @classmethod
    def from_hf_config(cls, cfg: Mapping[str, Any]) -> ModelArgs:
        arch = _architecture(cfg)
        _reject_unsupported_features(cfg)
        num_heads = _req(cfg, "num_attention_heads")
        num_kv_heads = cfg.get("num_key_value_heads") or num_heads
        if num_heads % num_kv_heads:
            raise UnsupportedModelError(
                f"num_key_value_heads ({num_kv_heads}) must divide "
                f"num_attention_heads ({num_heads})"
            )
        hidden = _req(cfg, "hidden_size")
        if arch == "Qwen2ForCausalLM":
            qkv_bias, o_bias, mlp_bias = True, False, False
        else:
            attention_bias = bool(cfg.get("attention_bias", False))
            qkv_bias, o_bias = attention_bias, attention_bias
            mlp_bias = bool(cfg.get("mlp_bias", False))
        return cls(
            architecture=arch,
            hidden_size=hidden,
            intermediate_size=_req(cfg, "intermediate_size"),
            num_layers=_req(cfg, "num_hidden_layers"),
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=cfg.get("head_dim") or hidden // num_heads,
            vocab_size=_req(cfg, "vocab_size"),
            rms_norm_eps=float(_req(cfg, "rms_norm_eps")),
            max_position_embeddings=_req(cfg, "max_position_embeddings"),
            rope=_rope_args(cfg),
            qkv_bias=qkv_bias,
            o_bias=o_bias,
            mlp_bias=mlp_bias,
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        )


def _req(cfg: Mapping[str, Any], key: str) -> Any:
    if cfg.get(key) is None:
        raise UnsupportedModelError(f"config.json is missing required key {key!r}")
    return cfg[key]


def _architecture(cfg: Mapping[str, Any]) -> str:
    archs = cfg.get("architectures") or []
    if len(archs) != 1:
        raise UnsupportedModelError(f"expected exactly one entry in 'architectures', got {archs}")
    arch = archs[0]
    if arch not in _SUPPORTED_ARCHS:
        raise unsupported_architecture_error(arch)
    return arch


def unsupported_architecture_error(arch: str) -> UnsupportedModelError:
    return UnsupportedModelError(
        f"architecture {arch!r} is not implemented in MiniServe; supported: "
        f"{list(_SUPPORTED_ARCHS)}. Other models (for example Gemma 3) are measured only "
        "through vLLM or transformers and must be labelled as such."
    )


def supported_architecture_names() -> list[str]:
    return list(_SUPPORTED_ARCHS)


def _reject_unsupported_features(cfg: Mapping[str, Any]) -> None:
    if cfg.get("use_sliding_window"):
        raise UnsupportedModelError(
            "sliding-window attention (use_sliding_window) is not supported"
        )
    if "sliding_attention" in (cfg.get("layer_types") or []):
        raise UnsupportedModelError("sliding-window attention (layer_types) is not supported")
    act = cfg.get("hidden_act", "silu")
    if act != "silu":
        raise UnsupportedModelError(f"hidden_act {act!r} is not supported (only 'silu')")


def _rope_args(cfg: Mapping[str, Any]) -> RopeArgs:
    if cfg.get("rope_parameters") is not None:
        params = dict(cfg["rope_parameters"])
    else:
        params = dict(cfg.get("rope_scaling") or {})
        params.setdefault("rope_theta", cfg.get("rope_theta", _DEFAULT_ROPE_THETA))
    partial = params.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0))
    if partial != 1.0:
        raise UnsupportedModelError(f"partial_rotary_factor {partial} is not supported (only 1.0)")
    if "rope_theta" not in params:
        raise UnsupportedModelError(f"rope_parameters has no rope_theta: {params}")

    rope_type = params.get("rope_type", params.get("type", "default"))
    theta = float(params["rope_theta"])
    if rope_type == "default":
        return RopeArgs(rope_type="default", theta=theta)
    if rope_type == "llama3":
        missing = [k for k in _LLAMA3_KEYS if params.get(k) is None]
        if missing:
            raise UnsupportedModelError(f"llama3 RoPE scaling is missing {missing}")
        return RopeArgs(
            rope_type="llama3",
            theta=theta,
            factor=float(params["factor"]),
            low_freq_factor=float(params["low_freq_factor"]),
            high_freq_factor=float(params["high_freq_factor"]),
            original_max_position_embeddings=int(params["original_max_position_embeddings"]),
        )
    raise UnsupportedModelError(
        f"RoPE type {rope_type!r} is not supported (only 'default' and 'llama3')"
    )
