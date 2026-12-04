"""Phase 1B acceptance: the P1 model with the paged backend equals the dense backend.

Two sequences are served step by step (chunked prefill mixed with decodes) through the paged KV
cache; every new token's logits must match a dense forward over the whole sequence.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from miniserve.attention.base import AttentionMetadata
from miniserve.attention.dense import DenseCausalBackend
from miniserve.attention.reference import PagedReferenceBackend
from miniserve.kv_cache.block_manager import BlockManager
from miniserve.kv_cache.cache_engine import CacheEngine
from miniserve.models.loader import load_model
from tests.paged_helpers import schedule_step

ATOL = 1e-4
# a: 13-token prompt in chunks 5+5+3, then 4 decodes; b: joins at step 2 with 7 tokens.
STEPS = [
    [("a", 5)],
    [("a", 5), ("b", 7)],
    [("a", 3), ("b", 1)],
    [("a", 1), ("b", 1)],
    [("a", 1), ("b", 1)],
    [("a", 1)],
    [("a", 1)],
]


def _tokens(n: int, seed: int) -> torch.Tensor:
    return torch.randint(0, 512, (n,), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("fixture", ["tiny_llama_dir", "tiny_qwen2_dir"])
@pytest.mark.parametrize("block_size", [1, 4, 16])
def test_paged_model_matches_dense(
    fixture: str, block_size: int, request: pytest.FixtureRequest
) -> None:
    model_dir: Path = request.getfixturevalue(fixture)
    model = load_model(model_dir, dtype=torch.float32, device="cpu").eval()
    totals = {"a": 0, "b": 0}
    for step in STEPS:
        for rid, n in step:
            totals[rid] += n
    tokens = {"a": _tokens(totals["a"], 1), "b": _tokens(totals["b"], 2)}

    # Dense reference: each whole sequence in one forward.
    model.set_attention_backend(DenseCausalBackend())
    expected = {}
    with torch.no_grad():
        for rid, ids in tokens.items():
            meta = AttentionMetadata.for_prefill([len(ids)])
            expected[rid] = model.compute_logits(model(ids, meta.positions(), meta))

    # Paged: step by step through the KV cache.
    cache = CacheEngine(model.args, 32, block_size, torch.float32, "cpu")
    bm = BlockManager(num_blocks=32, block_size=block_size)
    model.set_attention_backend(PagedReferenceBackend(cache))
    done = {"a": 0, "b": 0}
    with torch.no_grad():
        for step in STEPS:
            meta = schedule_step(bm, step)
            ids = torch.cat([tokens[rid][done[rid] : done[rid] + n] for rid, n in step])
            logits = model.compute_logits(model(ids, meta.positions(), meta))
            row = 0
            for rid, n in step:
                want = expected[rid][done[rid] : done[rid] + n]
                torch.testing.assert_close(logits[row : row + n], want, rtol=0, atol=ATOL)
                row += n
                done[rid] += n
    assert done == totals
    bm.free("a")
    bm.free("b")
    assert bm.num_free_blocks() == 32
