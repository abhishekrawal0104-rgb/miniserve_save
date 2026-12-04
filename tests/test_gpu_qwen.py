"""GPU check: Qwen2.5-0.5B-Instruct in float16 against transformers (run on Kaggle/Colab).

Downloads about 1 GB at the revision pinned in configs/models/qwen2.5-0.5b-instruct.yaml.
Tolerance (docs/DECISIONS.md): identical last-token argmax and max |delta logit| <= 0.1.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

pytestmark = pytest.mark.gpu

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "models" / "qwen2.5-0.5b-instruct.yaml"
MAX_ABS_LOGIT_DIFF = 0.1
PROMPTS = [
    "The capital of France is",
    "Paged attention stores the key-value cache in fixed-size blocks so that",
    "भारत की राजधानी",
    "আমি বাংলায় কথা বলি এবং",
]


@pytest.fixture(scope="module")
def qwen() -> tuple:
    if not torch.cuda.is_available():
        pytest.fail("this @gpu test needs CUDA; run it with -m gpu on a GPU machine")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from miniserve.models.loader import load_model, resolve_model_dir

    spec = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    model_dir = resolve_model_dir(spec["hf_id"], spec["revision"])
    ours = load_model(model_dir, dtype=torch.float16, device="cuda").eval()
    hf = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float16, attn_implementation="sdpa"
    ).to("cuda").eval()
    tok = AutoTokenizer.from_pretrained(model_dir)
    return ours, hf, tok


@pytest.mark.parametrize("prompt", PROMPTS, ids=["en-capital", "en-paged", "hi", "bn"])
def test_last_token_logits_match_transformers_fp16(qwen: tuple, prompt: str) -> None:
    from miniserve.attention.base import AttentionMetadata

    ours, hf, tok = qwen
    ids = torch.tensor(tok(prompt)["input_ids"], device="cuda")
    meta = AttentionMetadata.for_prefill([len(ids)], device="cuda")
    with torch.no_grad():
        hidden = ours(ids, meta.prefill_positions(), meta)
        got = ours.compute_logits(hidden[-1:]).float()[0]
        expected = hf(ids[None]).logits[0, -1].float()

    assert torch.isfinite(got).all(), "NaN/inf in MiniServe logits"
    assert torch.isfinite(expected).all(), "NaN/inf in transformers logits"
    max_diff = (got - expected).abs().max().item()
    assert got.argmax().item() == expected.argmax().item(), f"argmax differs (max diff {max_diff})"
    assert max_diff <= MAX_ABS_LOGIT_DIFF, f"max |delta logit| {max_diff} > {MAX_ABS_LOGIT_DIFF}"
