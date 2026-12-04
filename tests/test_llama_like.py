"""LlamaLikeModel against transformers on tiny random Llama and Qwen2 models (float32).

Phase 1A acceptance: logits match transformers (atol 1e-4) for several prompt lengths and for a
batch of sequences of different lengths flattened together.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM

from miniserve.attention.base import AttentionMetadata
from miniserve.models.llama_like import LlamaLikeModel, RMSNorm
from miniserve.models.loader import load_model

ATOL = 1e-4
ARCHS = ["tiny_llama_dir", "tiny_qwen2_dir"]


def _hf(model_dir: Path) -> torch.nn.Module:
    return AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="sdpa"
    ).eval()


def _ours(model_dir: Path) -> LlamaLikeModel:
    return load_model(model_dir, dtype=torch.float32, device="cpu").eval()


def _prompt(length: int, seed: int, vocab: int = 512) -> torch.Tensor:
    return torch.randint(0, vocab, (length,), generator=torch.Generator().manual_seed(seed))


def _our_logits(model: LlamaLikeModel, seqs: list[torch.Tensor]) -> torch.Tensor:
    meta = AttentionMetadata.for_prefill([len(s) for s in seqs])
    with torch.no_grad():
        hidden = model(torch.cat(seqs), meta.prefill_positions(), meta)
        return model.compute_logits(hidden)


def test_rmsnorm_matches_transformers() -> None:
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    x = torch.randn(7, 64)
    hf = LlamaRMSNorm(64, eps=1e-6)
    ours = RMSNorm(64, eps=1e-6)
    with torch.no_grad():
        hf.weight.uniform_(0.5, 1.5)
        ours.weight.copy_(hf.weight)
    torch.testing.assert_close(ours(x), hf(x), rtol=0, atol=1e-6)


@pytest.mark.parametrize("fixture", ARCHS)
def test_one_decoder_layer_matches_transformers(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    model_dir: Path = request.getfixturevalue(fixture)
    hf, ours = _hf(model_dir), _ours(model_dir)
    length = 9
    hidden = torch.randn(1, length, 64, generator=torch.Generator().manual_seed(3))
    positions = torch.arange(length)

    with torch.no_grad():
        cos_sin = hf.model.rotary_emb(hidden, positions[None])
        hf_out = hf.model.layers[0](hidden, position_embeddings=cos_sin, attention_mask=None)
        hf_out = hf_out[0] if isinstance(hf_out, tuple) else hf_out
        meta = AttentionMetadata.for_prefill([length])
        cos, sin = ours.rope_cos_sin(positions, hidden.dtype)
        our_out = ours.model.layers[0](hidden[0], cos, sin, meta)

    torch.testing.assert_close(our_out, hf_out[0], rtol=0, atol=1e-5)


@pytest.mark.parametrize("fixture", ARCHS)
@pytest.mark.parametrize("length", [1, 7, 33])
def test_full_model_logits_match_transformers(
    fixture: str, length: int, request: pytest.FixtureRequest
) -> None:
    model_dir: Path = request.getfixturevalue(fixture)
    hf, ours = _hf(model_dir), _ours(model_dir)
    ids = _prompt(length, seed=length)
    with torch.no_grad():
        expected = hf(ids[None]).logits[0]
    torch.testing.assert_close(_our_logits(ours, [ids]), expected, rtol=0, atol=ATOL)


@pytest.mark.parametrize("fixture", ARCHS)
def test_flattened_batch_matches_per_sequence_transformers(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    model_dir: Path = request.getfixturevalue(fixture)
    hf, ours = _hf(model_dir), _ours(model_dir)
    seqs = [_prompt(n, seed=100 + n) for n in (5, 12, 3)]

    got = _our_logits(ours, seqs)

    start = 0
    for s in seqs:
        with torch.no_grad():
            expected = hf(s[None]).logits[0]
        torch.testing.assert_close(got[start : start + len(s)], expected, rtol=0, atol=ATOL)
        start += len(s)


@pytest.mark.parametrize("fixture", ARCHS)
def test_compute_logits_on_selected_rows(fixture: str, request: pytest.FixtureRequest) -> None:
    """Only the rows that need a next token go through lm_head (last token of each sequence)."""
    ours = _ours(request.getfixturevalue(fixture))
    seqs = [_prompt(n, seed=n) for n in (4, 6)]
    meta = AttentionMetadata.for_prefill([len(s) for s in seqs])
    with torch.no_grad():
        hidden = ours(torch.cat(seqs), meta.prefill_positions(), meta)
        last_rows = meta.query_start_loc[1:] - 1
        selected = ours.compute_logits(hidden[last_rows])
        full = ours.compute_logits(hidden)
    assert selected.shape == (2, 512)
    torch.testing.assert_close(selected, full[last_rows])


def test_tied_embeddings_share_storage(tiny_qwen2_dir: Path, tiny_llama_dir: Path) -> None:
    tied, untied = _ours(tiny_qwen2_dir), _ours(tiny_llama_dir)
    assert tied.lm_head.weight is tied.model.embed_tokens.weight
    assert untied.lm_head.weight is not untied.model.embed_tokens.weight


def test_float16_cast_keeps_rope_in_float32(tiny_llama_dir: Path) -> None:
    model = load_model(tiny_llama_dir, dtype=torch.float16, device="cpu")
    assert model.model.embed_tokens.weight.dtype == torch.float16
    assert model.inv_freq.dtype == torch.float32
