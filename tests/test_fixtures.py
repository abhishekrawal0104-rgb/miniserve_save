"""Sanity checks for the tiny random model fixtures in conftest.py."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from tests.tiny_models import TINY_DIMS, build_tiny_model


@pytest.mark.parametrize(
    ("fixture_name", "arch", "tied"),
    [
        ("tiny_llama_dir", "LlamaForCausalLM", False),
        ("tiny_qwen2_dir", "Qwen2ForCausalLM", True),
    ],
)
def test_tiny_model_dir_loads_and_runs(
    fixture_name: str, arch: str, tied: bool, request: pytest.FixtureRequest
) -> None:
    model_dir: Path = request.getfixturevalue(fixture_name)
    assert (model_dir / "config.json").is_file()
    assert list(model_dir.glob("*.safetensors")), "weights must be saved as safetensors"

    config = AutoConfig.from_pretrained(model_dir)
    assert config.architectures == [arch]
    assert config.hidden_size == TINY_DIMS["hidden_size"]
    assert config.num_hidden_layers == TINY_DIMS["num_hidden_layers"]
    assert config.num_attention_heads == TINY_DIMS["num_attention_heads"]
    assert config.num_key_value_heads == TINY_DIMS["num_key_value_heads"]
    assert config.vocab_size == TINY_DIMS["vocab_size"]
    assert config.tie_word_embeddings is tied

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    input_ids = torch.tensor([[1, 5, 9, 42, 511]])
    with torch.no_grad():
        logits = model(input_ids).logits
    assert logits.shape == (1, 5, TINY_DIMS["vocab_size"])
    assert torch.isfinite(logits).all()


def test_tiny_models_are_deterministic(tiny_llama_dir: Path, tmp_path: Path) -> None:
    again = build_tiny_model("llama", tmp_path / "again")
    a = AutoModelForCausalLM.from_pretrained(tiny_llama_dir).state_dict()
    b = AutoModelForCausalLM.from_pretrained(again).state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
