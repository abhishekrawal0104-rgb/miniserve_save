"""GPU acceptance (P4): the MiniServe engine against Hugging Face greedy generation.

Qwen2.5-0.5B-Instruct, 64 greedy tokens per prompt, EOS ignored on both sides. MiniServe runs
every prompt in one continuous batch (chunked prefill, paged KV cache); HF runs each prompt
alone with ``generate``. Acceptance (docs/PROMPTS.md P4), in float16: the first generated token
matches for 100% of prompts and >= 95% of sequences are identical over all 64 tokens.

The same 32 prompts also run in float32 as a diagnostic: float32 rounding is ~8,000x finer, so
divergences caused by float16 near-ties should disappear there, while a real bug would not.

Both runs record our logits next to HF's. For every prompt the run folder
``results/gpu_equivalence/<run_id>/divergences.json`` holds (ids and numbers, never text):
- ``diverged_at``: first position where the tokens differ (null if all 64 match);
- ``hf_gap``: HF logit of HF's token minus HF logit of ours, at that position;
- ``our_gap``: our logit of our token minus our logit of HF's token, at that position;
- ``max_abs_logit_diff``: max |ours - HF| over the vocabulary and over every position whose
  input is still identical (up to and including the divergence).
A small ``hf_gap`` with a small ``max_abs_logit_diff`` is a near-tie; a large gap is a bug.
Run with ``-s`` to see the listing.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import yaml

pytestmark = pytest.mark.gpu

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "models" / "qwen2.5-0.5b-instruct.yaml"
NEW_TOKENS = 64
MIN_IDENTICAL = 0.95
KV_BUDGET_BYTES = 512 * 2**20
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


@dataclass
class Generation:
    dtype: str
    attention_backend: str
    ours: list[list[int]]
    hf_ids: list[list[int]]
    our_logits: list[torch.Tensor]  # per prompt [NEW_TOKENS, vocab], float32 on CPU
    hf_logits: list[torch.Tensor]


def _generate(dtype: str) -> Generation:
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
        model_dir, dtype=getattr(torch, dtype), attn_implementation="sdpa"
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
            hf_logits.append(torch.stack([lg[0].float().cpu() for lg in out.logits]))
    del hf
    torch.cuda.empty_cache()

    cfg = EngineConfig(model=spec["hf_id"], revision=spec["revision"], dtype=dtype,
                       device="cuda", kv_budget_bytes=KV_BUDGET_BYTES)
    engine = LLMEngine.from_config(cfg)
    recorded: dict[str, list[torch.Tensor]] = defaultdict(list)
    sample = engine.sampler.sample

    def recording_sample(logits, requests):  # test-only tap on the logits each step samples
        for row, req in zip(logits, requests, strict=True):
            recorded[req.request_id].append(row.float().cpu())
        return sample(logits, requests)

    engine.sampler.sample = recording_sample
    reqs = [engine.add_request(ids, max_new_tokens=NEW_TOKENS) for ids in prompts]
    engine.run_until_complete()
    backend = engine.attention_backend
    del engine
    torch.cuda.empty_cache()
    return Generation(
        dtype=dtype,
        attention_backend=backend,
        ours=[list(r.output_ids) for r in reqs],
        hf_ids=hf_ids,
        our_logits=[torch.stack(recorded[r.request_id]) for r in reqs],
        hf_logits=hf_logits,
    )


def float16_step(x: float) -> float:
    """Spacing between adjacent float16 values near |x| (normal range)."""
    return 2.0 ** (math.floor(math.log2(abs(x))) - 10) if x else 2.0**-24


def compare_prompt(gen: Generation, i: int) -> dict:
    """The per-prompt record described in the module docstring."""
    a, b = gen.ours[i], gen.hf_ids[i]
    pos = next((j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None)
    upto = (NEW_TOKENS - 1 if pos is None else pos) + 1  # positions whose input is identical
    ours_l, hf_l = gen.our_logits[i][:upto], gen.hf_logits[i][:upto]
    per_pos = (ours_l - hf_l).abs().amax(dim=-1)
    row: dict = {
        "prompt": i,
        "diverged_at": pos,
        "max_abs_logit_diff": per_pos.max().item(),
        "max_abs_logit_diff_at": int(per_pos.argmax()),
    }
    if pos is not None:
        top = hf_l[pos].max().item()
        row.update(
            ours_token=a[pos],
            hf_token=b[pos],
            hf_gap=(hf_l[pos][b[pos]] - hf_l[pos][a[pos]]).item(),
            our_gap=(ours_l[pos][a[pos]] - ours_l[pos][b[pos]]).item(),
            top_logit=top,
            float16_step_at_top=float16_step(top),
        )
    return row


def write_report(gen: Generation, rows: list[dict]) -> Path:
    from miniserve.utils.runs import create_run

    spec = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config = {"model": spec["hf_id"], "revision": spec["revision"], "dtype": gen.dtype,
              "new_tokens": NEW_TOKENS, "n_prompts": len(PROMPTS), "hf_attention": "sdpa",
              "kv_budget_bytes": KV_BUDGET_BYTES, "test": "tests/test_gpu_engine.py"}
    run = create_run("gpu_equivalence", config, seed=0, dtype=gen.dtype,
                     attention_backend=gen.attention_backend, results_root=REPO / "results")
    report = {
        "dtype": gen.dtype,
        "n_prompts": len(PROMPTS),
        "new_tokens": NEW_TOKENS,
        "first_token_matches": sum(o[0] == h[0] for o, h in zip(gen.ours, gen.hf_ids,
                                                                  strict=True)),
        "identical_sequences": sum(r["diverged_at"] is None for r in rows),
        "max_abs_logit_diff": max(r["max_abs_logit_diff"] for r in rows),
        "prompts": rows,
    }
    (run.path / "divergences.json").write_text(json.dumps(report, indent=2) + "\n",
                                               encoding="utf-8")
    run.finish()
    return run.path


def check_against_hf(gen: Generation) -> None:
    assert all(len(o) == NEW_TOKENS for o in gen.ours), "engine did not produce 64 tokens"
    assert all(len(h) == NEW_TOKENS for h in gen.hf_ids), "HF did not produce 64 tokens"
    rows = [compare_prompt(gen, i) for i in range(len(PROMPTS))]
    path = write_report(gen, rows)
    found = [r for r in rows if r["diverged_at"] is not None]
    worst = max(r["max_abs_logit_diff"] for r in rows)
    print(f"\n{gen.dtype}: {len(PROMPTS)} prompts, {len(found)} diverged within {NEW_TOKENS} "
          f"tokens; max |logit diff| before divergence {worst:.4g}; report {path}")
    for r in found:
        print(f"  prompt {r['prompt']:2d}: position {r['diverged_at']:2d}, "
              f"ours {r['ours_token']}, HF {r['hf_token']}, HF gap {r['hf_gap']:.4g}, "
              f"our gap {r['our_gap']:.4g}, max |diff| {r['max_abs_logit_diff']:.4g}, "
              f"float16 step {r['float16_step_at_top']:.4g}")
    listing = [(r["prompt"], r["diverged_at"], round(r["hf_gap"], 4)) for r in found]

    first_ok = sum(o[0] == h[0] for o, h in zip(gen.ours, gen.hf_ids, strict=True))
    assert first_ok == len(PROMPTS), f"first token differs: {listing}"
    identical = (len(PROMPTS) - len(found)) / len(PROMPTS)
    assert identical >= MIN_IDENTICAL, f"only {identical:.1%} identical; divergences {listing}"


@pytest.fixture(scope="module")
def fp16() -> Generation:
    return _generate("float16")


@pytest.fixture(scope="module")
def fp32() -> Generation:
    return _generate("float32")


def test_engine_matches_hf_greedy_fp16(fp16: Generation) -> None:
    check_against_hf(fp16)


def test_engine_matches_hf_greedy_fp32(fp32: Generation) -> None:
    check_against_hf(fp32)
