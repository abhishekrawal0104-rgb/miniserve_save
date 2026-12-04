"""Rotary position embeddings (RoPE), default and Llama 3 frequency scaling.

``inv_freq`` is computed exactly as transformers does (``modeling_rope_utils``), in float32,
so positions rotate identically. Layout is the Hugging Face "rotate half" convention: the
first half of each head dimension pairs with the second half (not interleaved pairs), which is
how Llama and Qwen2 checkpoints on the Hub store their q/k projection weights.
"""

from __future__ import annotations

import math

import torch

from miniserve.models.args import RopeArgs


def compute_inv_freq(rope: RopeArgs, head_dim: int) -> torch.Tensor:
    """Inverse frequencies [head_dim // 2] in float32: theta ** (-2i / head_dim), maybe scaled.

    Always computed on CPU (explicit device), so building the model under a ``meta`` device
    context still yields real values; callers move the result to their device.
    """
    steps = torch.arange(0, head_dim, 2, dtype=torch.int64, device="cpu")
    exponents = steps.to(torch.float32) / head_dim
    inv_freq = 1.0 / (rope.theta**exponents)
    if rope.rope_type == "llama3":
        inv_freq = _llama3_scale(inv_freq, rope)
    return inv_freq


def _llama3_scale(inv_freq: torch.Tensor, rope: RopeArgs) -> torch.Tensor:
    """Llama 3.1+ context extension: slow down low frequencies, keep high ones, blend between.

    Wavelengths longer than ``original_max / low_freq_factor`` are divided by ``factor``;
    those shorter than ``original_max / high_freq_factor`` are unchanged; the band in between
    is linearly interpolated in 1/wavelength.
    """
    assert rope.factor and rope.low_freq_factor and rope.high_freq_factor
    assert rope.original_max_position_embeddings
    factor, low, high = rope.factor, rope.low_freq_factor, rope.high_freq_factor
    old_len = rope.original_max_position_embeddings
    low_freq_wavelen = old_len / low
    high_freq_wavelen = old_len / high

    wavelen = 2 * math.pi / inv_freq
    scaled = torch.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
    smooth = (old_len / wavelen - low) / (high - low)
    smoothed = (1 - smooth) * scaled / factor + smooth * scaled
    is_medium = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
    return torch.where(is_medium, smoothed, scaled)


def rope_cos_sin(
    positions: torch.Tensor, inv_freq: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin tables [T, head_dim] for absolute ``positions`` [T], computed in float32."""
    freqs = positions.to(torch.float32)[:, None] * inv_freq.to(positions.device)[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate q [T, Hq, D] and k [T, Hkv, D] with per-token cos/sin [T, D]."""
    cos, sin = cos[:, None, :], sin[:, None, :]  # broadcast over heads
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
