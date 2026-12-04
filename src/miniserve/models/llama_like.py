"""One decoder implementation for Llama 3.x and Qwen2/2.5 (ARCHITECTURE §4).

    embed -> N x [RMSNorm -> attention -> +residual -> RMSNorm -> SwiGLU MLP -> +residual]
          -> RMSNorm -> lm_head (tied to the embedding when the config says so)

The forward pass runs on a flattened, token-major batch: ``input_ids`` [T] holds the new
tokens of every sequence back to back, ``positions`` [T] their absolute positions, and
``AttentionMetadata`` where each sequence starts. There is no padding, so mixing a 500-token
prefill chunk with twenty 1-token decodes costs exactly 520 rows.

Module names mirror Hugging Face (``model.layers.{i}.self_attn.q_proj`` ...) so the loader's
name mapping is short and easy to check.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from miniserve.attention.base import AttentionBackend, AttentionMetadata
from miniserve.attention.dense import DenseCausalBackend
from miniserve.models.args import ModelArgs
from miniserve.models.rope import apply_rope, compute_inv_freq, rope_cos_sin


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * weight, computed in float32 like transformers."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.to(torch.float32)
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(dtype)


class Attention(nn.Module):
    """Grouped-query attention: num_heads query heads share num_kv_heads K/V heads."""

    def __init__(self, args: ModelArgs, layer_idx: int, backend: AttentionBackend) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads, self.num_kv_heads, self.head_dim = (
            args.num_heads,
            args.num_kv_heads,
            args.head_dim,
        )
        self.scale = args.head_dim**-0.5
        q_out, kv_out = args.num_heads * args.head_dim, args.num_kv_heads * args.head_dim
        self.q_proj = nn.Linear(args.hidden_size, q_out, bias=args.qkv_bias)
        self.k_proj = nn.Linear(args.hidden_size, kv_out, bias=args.qkv_bias)
        self.v_proj = nn.Linear(args.hidden_size, kv_out, bias=args.qkv_bias)
        self.o_proj = nn.Linear(q_out, args.hidden_size, bias=args.o_bias)
        self.backend = backend

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, meta: AttentionMetadata
    ) -> torch.Tensor:
        t = x.shape[0]
        q = self.q_proj(x).view(t, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(t, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(t, self.num_kv_heads, self.head_dim)
        q, k = apply_rope(q, k, cos, sin)
        out = self.backend.forward(self.layer_idx, q, k, v, meta, self.scale)
        return self.o_proj(out.reshape(t, self.num_heads * self.head_dim))


class MLP(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x))."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        h, i, bias = args.hidden_size, args.intermediate_size, args.mlp_bias
        self.gate_proj = nn.Linear(h, i, bias=bias)
        self.up_proj = nn.Linear(h, i, bias=bias)
        self.down_proj = nn.Linear(i, h, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int, backend: AttentionBackend) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(args.hidden_size, args.rms_norm_eps)
        self.self_attn = Attention(args, layer_idx, backend)
        self.post_attention_layernorm = RMSNorm(args.hidden_size, args.rms_norm_eps)
        self.mlp = MLP(args)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, meta: AttentionMetadata
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, meta)
        return x + self.mlp(self.post_attention_layernorm(x))


class DecoderStack(nn.Module):
    """The ``model.*`` part of a Hugging Face checkpoint: embedding, layers, final norm."""

    def __init__(self, args: ModelArgs, backend: AttentionBackend) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = nn.ModuleList(
            DecoderLayer(args, i, backend) for i in range(args.num_layers)
        )
        self.norm = RMSNorm(args.hidden_size, args.rms_norm_eps)


class LlamaLikeModel(nn.Module):
    def __init__(self, args: ModelArgs, backend: AttentionBackend | None = None) -> None:
        super().__init__()
        self.args = args
        self.backend: AttentionBackend = backend or DenseCausalBackend()
        self.model = DecoderStack(args, self.backend)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        # A plain attribute, not a buffer: model.to(float16) must not round the frequencies.
        self._inv_freq = compute_inv_freq(args.rope, args.head_dim)
        self.tie_weights()

    @property
    def inv_freq(self) -> torch.Tensor:
        return self._inv_freq

    def tie_weights(self) -> None:
        """Share one Parameter between the embedding and lm_head when the config ties them."""
        if self.args.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def set_attention_backend(self, backend: AttentionBackend) -> None:
        self.backend = backend
        for layer in self.model.layers:
            layer.self_attn.backend = backend

    def rope_cos_sin(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return rope_cos_sin(positions, self._inv_freq, dtype)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, meta: AttentionMetadata
    ) -> torch.Tensor:
        """input_ids [T], positions [T] -> final hidden states [T, hidden_size]."""
        x = self.model.embed_tokens(input_ids)
        cos, sin = self.rope_cos_sin(positions, x.dtype)  # shared by every layer
        for layer in self.model.layers:
            x = layer(x, cos, sin, meta)
        return self.model.norm(x)

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Logits [N, vocab] for only the rows that need a next token."""
        return self.lm_head(hidden)
