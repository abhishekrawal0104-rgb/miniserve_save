"""CacheEngine: layout, sizing and the KV scatter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from miniserve.kv_cache.cache_engine import CacheEngine, bytes_per_block, num_blocks_for_budget
from miniserve.models.args import ModelArgs


@pytest.fixture()
def args(tiny_llama_dir: Path) -> ModelArgs:
    return ModelArgs.from_hf_config(json.loads((tiny_llama_dir / "config.json").read_text()))


def test_bytes_per_block_formula(args: ModelArgs) -> None:
    # 2 (K and V) * layers * B * kv_heads * head_dim * bytes
    assert bytes_per_block(args, block_size=16, dtype=torch.float16) == 2 * 2 * 16 * 2 * 16 * 2
    assert bytes_per_block(args, block_size=16, dtype=torch.float32) == 2 * 2 * 16 * 2 * 16 * 4


def test_num_blocks_for_budget(args: ModelArgs) -> None:
    per_block = bytes_per_block(args, block_size=16, dtype=torch.float32)
    assert num_blocks_for_budget(10 * per_block + 1, per_block) == 10
    with pytest.raises(ValueError, match="budget"):
        num_blocks_for_budget(per_block - 1, per_block)


def test_cache_layout(args: ModelArgs) -> None:
    cache = CacheEngine(args, num_blocks=5, block_size=4, dtype=torch.float32, device="cpu")
    assert len(cache.k_caches) == len(cache.v_caches) == args.num_layers
    assert cache.k_caches[0].shape == (5, 4, args.num_kv_heads, args.head_dim)
    assert cache.total_bytes == 5 * bytes_per_block(args, 4, torch.float32)


def test_write_kv_scatters_to_slots(args: ModelArgs) -> None:
    cache = CacheEngine(args, num_blocks=4, block_size=4, dtype=torch.float32, device="cpu")
    slots = torch.tensor([13, 2, 7])  # block 3 offset 1, block 0 offset 2, block 1 offset 3
    k = torch.randn(3, args.num_kv_heads, args.head_dim)
    v = torch.randn(3, args.num_kv_heads, args.head_dim)
    cache.write_kv(1, k, v, slots)

    torch.testing.assert_close(cache.k_caches[1][3, 1], k[0])
    torch.testing.assert_close(cache.k_caches[1][0, 2], k[1])
    torch.testing.assert_close(cache.v_caches[1][1, 3], v[2])
    assert cache.k_caches[0].abs().sum() == 0, "other layers untouched"
    flat_k, _ = cache.flat(1)
    torch.testing.assert_close(flat_k[slots], k)
