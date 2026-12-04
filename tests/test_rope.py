"""RoPE (default and llama3 scaling) against transformers."""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb

from miniserve.models.args import RopeArgs
from miniserve.models.rope import apply_rope, compute_inv_freq, rope_cos_sin

LLAMA3_PARAMS = {
    "rope_type": "llama3",
    "rope_theta": 500000.0,
    "factor": 32.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 8192,
}


def _hf_config(head_dim: int, rope_parameters: dict) -> LlamaConfig:
    return LlamaConfig(
        hidden_size=head_dim * 4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        rope_parameters=rope_parameters,
        max_position_embeddings=131072,
    )


def _our_rope(params: dict) -> RopeArgs:
    return RopeArgs(
        rope_type=params["rope_type"],
        theta=params["rope_theta"],
        factor=params.get("factor"),
        low_freq_factor=params.get("low_freq_factor"),
        high_freq_factor=params.get("high_freq_factor"),
        original_max_position_embeddings=params.get("original_max_position_embeddings"),
    )


@pytest.mark.parametrize("head_dim", [16, 64, 128])
@pytest.mark.parametrize("theta", [10000.0, 1000000.0])
def test_default_inv_freq_matches_transformers(head_dim: int, theta: float) -> None:
    params = {"rope_type": "default", "rope_theta": theta}
    hf = LlamaRotaryEmbedding(_hf_config(head_dim, params)).inv_freq
    ours = compute_inv_freq(_our_rope(params), head_dim)
    assert ours.dtype == torch.float32
    torch.testing.assert_close(ours, hf, rtol=0, atol=0)


@pytest.mark.parametrize("head_dim", [16, 64, 128])
def test_llama3_inv_freq_matches_transformers(head_dim: int) -> None:
    hf, _ = ROPE_INIT_FUNCTIONS["llama3"](_hf_config(head_dim, LLAMA3_PARAMS))
    ours = compute_inv_freq(_our_rope(LLAMA3_PARAMS), head_dim)
    torch.testing.assert_close(ours, hf, rtol=0, atol=0)
    # Scaling must actually change something (low frequencies are divided by `factor`).
    plain = compute_inv_freq(_our_rope({"rope_type": "default", "rope_theta": 500000.0}), head_dim)
    assert not torch.equal(ours, plain)


@pytest.mark.parametrize(
    "params",
    [{"rope_type": "default", "rope_theta": 10000.0}, LLAMA3_PARAMS],
    ids=["default", "llama3"],
)
def test_cos_sin_and_apply_rope_match_transformers(params: dict) -> None:
    head_dim, n_heads, n_kv = 16, 4, 2
    hf_rope = LlamaRotaryEmbedding(_hf_config(head_dim, params))
    positions = torch.tensor([0, 1, 2, 7, 100, 4095, 9000])
    t = len(positions)
    g = torch.Generator().manual_seed(0)
    q = torch.randn(t, n_heads, head_dim, generator=g)
    k = torch.randn(t, n_kv, head_dim, generator=g)

    hf_cos, hf_sin = hf_rope(q, positions[None, :])  # [1, T, D]
    cos, sin = rope_cos_sin(positions, compute_inv_freq(_our_rope(params), head_dim), q.dtype)
    torch.testing.assert_close(cos, hf_cos[0], rtol=0, atol=1e-6)
    torch.testing.assert_close(sin, hf_sin[0], rtol=0, atol=1e-6)

    # transformers uses [B, H, T, D]; we use token-major [T, H, D].
    hf_q, hf_k = apply_rotary_pos_emb(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], hf_cos, hf_sin
    )
    our_q, our_k = apply_rope(q, k, cos, sin)
    torch.testing.assert_close(our_q, hf_q[0].transpose(0, 1), rtol=0, atol=1e-5)
    torch.testing.assert_close(our_k, hf_k[0].transpose(0, 1), rtol=0, atol=1e-5)


def test_rope_is_identity_at_position_zero() -> None:
    rope = RopeArgs(rope_type="default", theta=10000.0)
    q = torch.randn(1, 2, 8)
    cos, sin = rope_cos_sin(torch.tensor([0]), compute_inv_freq(rope, 8), q.dtype)
    out_q, out_k = apply_rope(q, q.clone(), cos, sin)
    torch.testing.assert_close(out_q, q)
    torch.testing.assert_close(out_k, q)
