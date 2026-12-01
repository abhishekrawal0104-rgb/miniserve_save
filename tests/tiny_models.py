"""Tiny randomly initialised Llama and Qwen2 models for CPU tests (no downloads).

Kept outside conftest.py so tests can import the builder and dimensions directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

TINY_SEED = 0

# hidden 64 / 4 heads -> head_dim 16; 2 KV heads -> grouped-query attention with group size 2.
TINY_DIMS: dict[str, int] = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 512,
    "max_position_embeddings": 256,
}

Arch = Literal["llama", "qwen2"]


def tiny_config(arch: Arch) -> LlamaConfig | Qwen2Config:
    """Build the config. Llama is untied, Qwen2 is tied, so both lm_head paths get tested."""
    if arch == "llama":
        return LlamaConfig(**TINY_DIMS, tie_word_embeddings=False)
    if arch == "qwen2":
        return Qwen2Config(**TINY_DIMS, tie_word_embeddings=True)
    raise ValueError(f"unknown tiny arch {arch!r}; expected 'llama' or 'qwen2'")


def build_tiny_model(arch: Arch, out_dir: Path, seed: int = TINY_SEED) -> Path:
    """Initialise a tiny model with a fixed seed and save it (safetensors) to ``out_dir``."""
    config = tiny_config(arch)
    config.architectures = [
        "LlamaForCausalLM" if arch == "llama" else "Qwen2ForCausalLM"
    ]
    torch.manual_seed(seed)
    model_cls = LlamaForCausalLM if arch == "llama" else Qwen2ForCausalLM
    model = model_cls(config).to(torch.float32).eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    save_byte_tokenizer(out_dir)
    return out_dir


def save_byte_tokenizer(out_dir: Path) -> None:
    """A byte-level tokenizer with no merges: ids 0-255 (one per UTF-8 byte), so it fits the
    512-token tiny vocabulary. Non-Latin scripts take several tokens per character."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {ch: i for i, ch in enumerate(sorted(alphabet))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    PreTrainedTokenizerFast(tokenizer_object=tok).save_pretrained(out_dir)
