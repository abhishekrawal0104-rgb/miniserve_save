"""Architecture registry."""

from __future__ import annotations

import pytest

from miniserve.models.args import UnsupportedModelError
from miniserve.models.llama_like import LlamaLikeModel
from miniserve.models.registry import get_model_class, supported_architectures


def test_supported_architectures() -> None:
    assert supported_architectures() == ["LlamaForCausalLM", "Qwen2ForCausalLM"]
    for arch in supported_architectures():
        assert get_model_class(arch) is LlamaLikeModel


def test_unsupported_architecture_error_is_clear() -> None:
    with pytest.raises(UnsupportedModelError) as err:
        get_model_class("Gemma3ForCausalLM")
    msg = str(err.value)
    assert "Gemma3ForCausalLM" in msg
    assert "LlamaForCausalLM" in msg and "Qwen2ForCausalLM" in msg
    assert "vLLM" in msg
