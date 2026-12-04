"""CacheEngine: the per-layer K and V tensors of the paged KV pool (ARCHITECTURE §5.1, §5.3).

Layout per layer: ``[num_blocks, block_size, num_kv_heads, head_dim]``. Viewed flat as
``[num_blocks * block_size, num_kv_heads, head_dim]``, row ``slot`` holds one token, where
``slot = block_id * block_size + offset`` (computed by the BlockManager).
"""

from __future__ import annotations

import logging

import torch

from miniserve.attention.base import AttentionMetadata
from miniserve.models.args import ModelArgs

logger = logging.getLogger(__name__)


def bytes_per_block(args: ModelArgs, block_size: int, dtype: torch.dtype) -> int:
    """2 (K and V) * layers * block_size * kv_heads * head_dim * bytes per element."""
    elem = torch.empty((), dtype=dtype).element_size()
    return 2 * args.num_layers * block_size * args.num_kv_heads * args.head_dim * elem


def num_blocks_for_budget(kv_budget_bytes: int, block_bytes: int) -> int:
    """Blocks that fit in an explicit KV budget (capacity experiments, §5.3)."""
    num_blocks = kv_budget_bytes // block_bytes
    if num_blocks < 1:
        raise ValueError(
            f"KV budget {kv_budget_bytes} B is smaller than one block ({block_bytes} B)"
        )
    return num_blocks


class CacheEngine:
    def __init__(
        self,
        args: ModelArgs,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        self.args = args
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.dtype = dtype
        shape = (num_blocks, block_size, args.num_kv_heads, args.head_dim)
        layers = range(args.num_layers)
        self.k_caches = [torch.zeros(shape, dtype=dtype, device=device) for _ in layers]
        self.v_caches = [torch.zeros(shape, dtype=dtype, device=device) for _ in layers]
        self.total_bytes = num_blocks * bytes_per_block(args, block_size, dtype)
        logger.info(
            "KV cache: %d blocks x %d tokens, %.1f MiB, %s on %s",
            num_blocks, block_size, self.total_bytes / 2**20, dtype, device,
        )

    def flat(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """K and V of one layer as ``[num_slots, num_kv_heads, head_dim]`` views (no copy)."""
        k, v = self.k_caches[layer], self.v_caches[layer]
        return k.view(-1, *k.shape[2:]), v.view(-1, *v.shape[2:])

    def write_kv(
        self, layer: int, k: torch.Tensor, v: torch.Tensor, slot_mapping: torch.Tensor
    ) -> None:
        """Scatter this step's new keys/values [T, Hkv, D] into their slots (one op per tensor)."""
        flat_k, flat_v = self.flat(layer)
        flat_k[slot_mapping] = k.to(self.dtype)
        flat_v[slot_mapping] = v.to(self.dtype)


def profile_num_blocks(
    model: torch.nn.Module,
    *,
    block_size: int,
    max_num_batched_tokens: int,
    kv_fraction: float,
    device: torch.device | str,
) -> int:
    """Blocks that fit in GPU memory after weights and one worst-case forward (§5.3).

    Runs one dense forward over ``max_num_batched_tokens`` tokens to measure the activation
    peak, then sizes the pool from what remains:
    ``floor((free - activation_peak) * kv_fraction / bytes_per_block)``.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("profile_num_blocks needs CUDA; use kv_budget_bytes on CPU")
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)

    ids = torch.zeros(max_num_batched_tokens, dtype=torch.long, device=device)
    meta = AttentionMetadata.for_prefill([max_num_batched_tokens], device=device)
    with torch.no_grad():
        hidden = model(ids, meta.positions(), meta)
        model.compute_logits(hidden[-1:])
    torch.cuda.synchronize(device)
    activation_peak = torch.cuda.max_memory_allocated(device) - baseline
    del hidden
    torch.cuda.empty_cache()

    free, total = torch.cuda.mem_get_info(device)
    dtype = next(model.parameters()).dtype
    per_block = bytes_per_block(model.args, block_size, dtype)
    available = max(free - activation_peak, 0)
    num_blocks = int(available * kv_fraction // per_block)
    logger.info(
        "profile: free %.2f GiB of %.2f GiB, activation peak %.2f GiB -> %d blocks",
        free / 2**30, total / 2**30, activation_peak / 2**30, num_blocks,
    )
    if num_blocks < 1:
        raise RuntimeError("no GPU memory left for the KV cache")
    return num_blocks
