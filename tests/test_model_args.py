"""ModelArgs parsing from Hugging Face config.json dicts (both RoPE config formats)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from miniserve.models.args import ModelArgs, UnsupportedModelError

# Qwen2.5-0.5B-Instruct config.json at revision 7ae557604adf67be50417f59c2c2f167def9a775
# (old format: top-level rope_theta).
QWEN25_05B = {
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_act": "silu",
    "hidden_size": 896,
    "intermediate_size": 4864,
    "max_position_embeddings": 32768,
    "num_attention_heads": 14,
    "num_hidden_layers": 24,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "sliding_window": 32768,
    "tie_word_embeddings": True,
    "use_sliding_window": False,
    "vocab_size": 151936,
}

# A Llama-3.2-style config in the old format (rope_scaling with rope_type llama3). Values are
# only parsing inputs for this test.
LLAMA32_STYLE = {
    "architectures": ["LlamaForCausalLM"],
    "attention_bias": False,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "max_position_embeddings": 131072,
    "mlp_bias": False,
    "num_attention_heads": 32,
    "num_hidden_layers": 16,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-05,
    "rope_scaling": {
        "factor": 32.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
        "rope_type": "llama3",
    },
    "rope_theta": 500000.0,
    "tie_word_embeddings": True,
    "vocab_size": 128256,
}


def test_qwen25_old_format() -> None:
    a = ModelArgs.from_hf_config(QWEN25_05B)
    assert a.architecture == "Qwen2ForCausalLM"
    assert a.head_dim == 64  # 896 / 14
    assert (a.num_heads, a.num_kv_heads, a.num_layers) == (14, 2, 24)
    assert a.rope.rope_type == "default"
    assert a.rope.theta == 1000000.0
    assert a.qkv_bias and not a.o_bias and not a.mlp_bias
    assert a.tie_word_embeddings


def test_llama32_old_format_llama3_rope() -> None:
    a = ModelArgs.from_hf_config(LLAMA32_STYLE)
    assert a.head_dim == 64
    assert a.rope.rope_type == "llama3"
    assert a.rope.theta == 500000.0
    assert a.rope.factor == 32.0
    assert a.rope.low_freq_factor == 1.0
    assert a.rope.high_freq_factor == 4.0
    assert a.rope.original_max_position_embeddings == 8192
    assert not a.qkv_bias and not a.o_bias and not a.mlp_bias


def test_new_format_rope_parameters() -> None:
    cfg = {k: v for k, v in LLAMA32_STYLE.items() if k not in ("rope_scaling", "rope_theta")}
    cfg["rope_parameters"] = {**LLAMA32_STYLE["rope_scaling"], "rope_theta": 500000.0}
    assert ModelArgs.from_hf_config(cfg) == ModelArgs.from_hf_config(LLAMA32_STYLE)


def test_saved_tiny_configs_parse(tiny_llama_dir: Path, tiny_qwen2_dir: Path) -> None:
    llama = ModelArgs.from_hf_config(json.loads((tiny_llama_dir / "config.json").read_text()))
    qwen = ModelArgs.from_hf_config(json.loads((tiny_qwen2_dir / "config.json").read_text()))
    assert llama.head_dim == qwen.head_dim == 16
    assert not llama.tie_word_embeddings and qwen.tie_word_embeddings
    assert qwen.qkv_bias and not llama.qkv_bias


def test_llama_attention_bias_covers_qkv_and_o() -> None:
    a = ModelArgs.from_hf_config({**LLAMA32_STYLE, "attention_bias": True, "mlp_bias": True})
    assert a.qkv_bias and a.o_bias and a.mlp_bias


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"architectures": ["Gemma3ForCausalLM"]}, "Gemma3ForCausalLM"),
        ({"architectures": ["A", "B"]}, "exactly one"),
        ({"use_sliding_window": True}, "sliding"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "yarn"),
        ({"partial_rotary_factor": 0.5}, "partial_rotary_factor"),
        ({"num_key_value_heads": 3}, "num_key_value_heads"),
    ],
)
def test_unsupported_features_raise(change: dict, match: str) -> None:
    with pytest.raises(UnsupportedModelError, match=match):
        ModelArgs.from_hf_config({**QWEN25_05B, **change})


def test_llama3_rope_requires_all_parameters() -> None:
    cfg = {**LLAMA32_STYLE, "rope_scaling": {"rope_type": "llama3", "factor": 32.0}}
    with pytest.raises(UnsupportedModelError, match="low_freq_factor"):
        ModelArgs.from_hf_config(cfg)


def test_missing_required_key_raises() -> None:
    cfg = {k: v for k, v in QWEN25_05B.items() if k != "hidden_size"}
    with pytest.raises(UnsupportedModelError, match="hidden_size"):
        ModelArgs.from_hf_config(cfg)
