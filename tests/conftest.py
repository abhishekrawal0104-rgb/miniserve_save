"""Shared pytest fixtures: tiny random Llama and Qwen2 models saved to a temp dir."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.tiny_models import build_tiny_model


@pytest.fixture(scope="session")
def tiny_llama_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A saved tiny LlamaForCausalLM (hidden 64, 2 layers, 4 heads, 2 KV heads, vocab 512)."""
    return build_tiny_model("llama", tmp_path_factory.mktemp("tiny_llama"))


@pytest.fixture(scope="session")
def tiny_qwen2_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A saved tiny Qwen2ForCausalLM (same sizes, q/k/v biases, tied embeddings)."""
    return build_tiny_model("qwen2", tmp_path_factory.mktemp("tiny_qwen2"))
