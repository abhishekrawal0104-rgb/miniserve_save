"""GPU acceptance (P4): the MiniServe engine against Hugging Face greedy generation.

Qwen2.5-0.5B-Instruct, float16, 64 greedy tokens per prompt, EOS ignored on both sides.
MiniServe runs every prompt in one continuous batch (chunked prefill, paged KV cache); HF runs
each prompt alone with ``generate``. Acceptance (docs/PROMPTS.md P4): the first generated token
matches for 100% of prompts and >= 95% of sequences are identical over all 64 tokens. Every
divergence is printed with its position and the HF logit gap between the two candidate tokens
(a small gap means a float16 near-tie, not a bug). Run with ``-s`` to see the listing.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

pytestmark = pytest.mark.gpu

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "models" / "qwen2.5-0.5b-instruct.yaml"
NEW_TOKENS = 64
MIN_IDENTICAL = 0.95
TOPICS = [
    "the water cycle", "how vaccines work", "the history of the printing press",
    "why the sky is blue", "the rules of cricket", "how a compiler works",
    "monsoon rains in India", "the life of honeybees", "how to bake bread",
    "the causes of inflation", "black holes", "the Indus Valley civilisation",
    "how solar panels work", "the game of chess", "photosynthesis", "the internet",
    "volcanoes", "the human heart", "classical music", "railways in India",
    "the moon landing", "recycling plastic", "earthquakes", "the Silk Road",
]
OTHER = [
    "भारत की राजधानी के बारे में एक छोटा अनुच्छेद लिखिए।",
    "मानसून क्यों आता है? समझाइए।",
    "আমি বাংলায় কথা বলি এবং",
    "தமிழ்நாட்டின் தலைநகரம்",
    "def fibonacci(n):",
    "Translate to French: The weather is nice today.",
    "1, 1, 2, 3, 5, 8,",
    "Q: What is 17 times 23?\nA:",
]
PROMPTS = [f"Write a short paragraph about {t}." for t in TOPICS] + OTHER


@pytest.fixture(scope="module")
def outputs() -> tuple[list[list[int]], list[list[int]], list[list[torch.Tensor]]]:
    if not torch.cuda.is_available():
        pytest.fail("this @gpu test needs CUDA; run it with -m gpu on a GPU machine")
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    from miniserve.config import EngineConfig
    from miniserve.engine import LLMEngine
    from miniserve.models.loader import resolve_model_dir

    spec = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    model_dir = resolve_model_dir(spec["hf_id"], spec["revision"])
    tok = AutoTokenizer.from_pretrained(model_dir)
    prompts = [tok(p)["input_ids"] for p in PROMPTS]

    hf = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float16, attn_implementation="sdpa"
    ).to("cuda").eval()
    hf.generation_config = GenerationConfig(pad_token_id=tok.pad_token_id or 0)  # greedy, no EOS
    hf_ids, hf_logits = [], []
    with torch.no_grad():
        for ids in prompts:
            x = torch.tensor([ids], device="cuda")
            out = hf.generate(x, attention_mask=torch.ones_like(x), do_sample=False,
                              max_new_tokens=NEW_TOKENS, output_logits=True,
                              return_dict_in_generate=True)
            hf_ids.append(out.sequences[0, len(ids):].tolist())
            hf_logits.append([lg[0].float().cpu() for lg in out.logits])
    del hf
    torch.cuda.empty_cache()

    cfg = EngineConfig(model=spec["hf_id"], revision=spec["revision"], dtype="float16",
                       device="cuda", kv_budget_bytes=512 * 2**20)
    engine = LLMEngine.from_config(cfg)
    reqs = [engine.add_request(ids, max_new_tokens=NEW_TOKENS) for ids in prompts]
    engine.run_until_complete()
    ours = [list(r.output_ids) for r in reqs]
    return ours, hf_ids, hf_logits


def _divergences(ours, hf_ids, hf_logits) -> list[tuple[int, int, int, int, float]]:
    """(prompt index, position, our token, HF token, HF logit[HF tok] - logit[our tok])."""
    found = []
    for i, (a, b) in enumerate(zip(ours, hf_ids, strict=True)):
        pos = next((j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None)
        if pos is not None:
            lg = hf_logits[i][pos]
            found.append((i, pos, a[pos], b[pos], (lg[b[pos]] - lg[a[pos]]).item()))
    return found


def test_engine_matches_hf_greedy_fp16(outputs) -> None:
    ours, hf_ids, hf_logits = outputs
    assert all(len(o) == NEW_TOKENS for o in ours), "engine did not produce 64 tokens"
    assert all(len(h) == NEW_TOKENS for h in hf_ids), "HF did not produce 64 tokens"
    found = _divergences(ours, hf_ids, hf_logits)
    print(f"\n{len(PROMPTS)} prompts, {len(found)} diverged within {NEW_TOKENS} tokens")
    for i, pos, a, b, gap in found:
        print(f"  prompt {i:2d}: position {pos:2d}, ours {a}, HF {b}, HF logit gap {gap:.4f}")
    listing = [(i, pos, round(gap, 4)) for i, pos, _, _, gap in found]

    first_ok = sum(o[0] == h[0] for o, h in zip(ours, hf_ids, strict=True))
    assert first_ok == len(PROMPTS), f"first token differs: {listing}"
    identical = (len(PROMPTS) - len(found)) / len(PROMPTS)
    assert identical >= MIN_IDENTICAL, f"only {identical:.1%} identical; divergences {listing}"
