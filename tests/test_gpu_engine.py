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

Phase 1E: every check runs for both paged backends (``reference`` and ``paged_batched``), on the
same HF generation, each with its own run folder. ``paged_batched`` is also compared directly
with ``reference``: float32 logits must agree within ``MAX_BACKEND_LOGIT_DIFF`` at every
position where both backends have produced the same tokens so far (the float16 comparison is
recorded, not asserted). The float16 acceptance bar is unchanged for both backends.
Run with ``-s`` to see the listing.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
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
# test variant -> (engine.attention_backend, engine.attention_kernel)
VARIANTS = {"reference": ("reference", "default"), "paged_batched": ("paged_batched", "default"),
            "paged_batched_efficient": ("paged_batched", "efficient")}
BACKENDS = list(VARIANTS)
MAX_BACKEND_LOGIT_DIFF = 1e-3  # float32, paged_batched vs reference (approved 2026-12-04)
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
    backend: str  # engine.attention_backend asked for
    attention_backend: str  # what the engine reports it ran
    ours: list[list[int]]
    hf_ids: list[list[int]]
    our_logits: list[torch.Tensor]  # per prompt [NEW_TOKENS, vocab], float32 on CPU
    hf_logits: list[torch.Tensor]
    max_num_seqs: int = 64  # 64: all 32 prompts in one batch; 1: one prompt at a time
    rows: list[dict] = field(default_factory=list)  # compare_prompt per prompt
    report_dir: Path | None = None  # results/gpu_equivalence/<run_id>


def _tokenized_prompts() -> list[list[int]]:
    from transformers import AutoTokenizer

    from miniserve.models.loader import resolve_model_dir

    spec = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(resolve_model_dir(spec["hf_id"], spec["revision"]))
    return [tok(p)["input_ids"] for p in PROMPTS]


def _hf_generate(dtype: str) -> tuple[list[list[int]], list[list[int]], list[torch.Tensor]]:
    """Token ids of the prompts, HF's greedy continuations and HF's logits per step."""
    if not torch.cuda.is_available():
        pytest.fail("this @gpu test needs CUDA; run it with -m gpu on a GPU machine")
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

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
    return prompts, hf_ids, hf_logits


def _engine_generate(dtype: str, backend: str, prompts: list[list[int]], max_num_seqs: int = 64
                     ) -> tuple[str, list[list[int]], list[torch.Tensor]]:
    """MiniServe's greedy outputs and the logits it sampled from, all prompts in one batch."""
    from miniserve.config import EngineConfig, SchedulerConfig
    from miniserve.engine import LLMEngine

    spec = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    attention_backend, attention_kernel = VARIANTS[backend]
    cfg = EngineConfig(model=spec["hf_id"], revision=spec["revision"], dtype=dtype,
                       device="cuda", kv_budget_bytes=KV_BUDGET_BYTES,
                       attention_backend=attention_backend, attention_kernel=attention_kernel,
                       scheduler=SchedulerConfig(max_num_seqs=max_num_seqs))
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
    name = engine.attention_backend
    del engine
    torch.cuda.empty_cache()
    return name, [list(r.output_ids) for r in reqs], [torch.stack(recorded[r.request_id])
                                                      for r in reqs]


def _generate_all(dtype: str) -> dict[str, Generation]:
    """One HF generation, then each backend; each backend's report is written as soon as it
    has run (the engine runs in between keep run IDs, which are per second, distinct)."""
    prompts, hf_ids, hf_logits = _hf_generate(dtype)
    out = {}
    for backend in BACKENDS:
        name, ours, logits = _engine_generate(dtype, backend, prompts)
        gen = Generation(dtype=dtype, backend=backend, attention_backend=name, ours=ours,
                         hf_ids=hf_ids, our_logits=logits, hf_logits=hf_logits)
        gen.rows = [compare_prompt(gen, i) for i in range(len(PROMPTS))]
        gen.report_dir = write_report(gen, gen.rows)
        out[backend] = gen
    return out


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
              "kv_budget_bytes": KV_BUDGET_BYTES, "test": "tests/test_gpu_engine.py",
              "attention_backend_requested": gen.backend, "max_num_seqs": gen.max_num_seqs}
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
        "all_logits_finite": all(bool(torch.isfinite(x).all()) for x in gen.our_logits),
        "prompts": rows,
    }
    (run.path / "divergences.json").write_text(json.dumps(report, indent=2) + "\n",
                                               encoding="utf-8")
    run.finish()
    return run.path


def check_against_hf(gen: Generation) -> None:
    assert all(len(o) == NEW_TOKENS for o in gen.ours), "engine did not produce 64 tokens"
    assert all(len(h) == NEW_TOKENS for h in gen.hf_ids), "HF did not produce 64 tokens"
    assert all(torch.isfinite(x).all() for x in gen.our_logits), "NaN/inf in MiniServe logits"
    assert all(torch.isfinite(x).all() for x in gen.hf_logits), "NaN/inf in HF logits"
    rows, path = gen.rows, gen.report_dir
    found = [r for r in rows if r["diverged_at"] is not None]
    worst = max(r["max_abs_logit_diff"] for r in rows)
    print(f"\n{gen.dtype} {gen.attention_backend}: {len(PROMPTS)} prompts, {len(found)} "
          f"diverged within {NEW_TOKENS} tokens; max |logit diff| before divergence "
          f"{worst:.4g}; report {path}")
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


def compare_backends(ref: Generation, bat: Generation) -> dict:
    """paged_batched vs reference logits, per prompt, over the positions where both backends
    have produced the same tokens so far (so their inputs are identical)."""
    per_prompt, sq_sum, count = [], 0.0, 0
    for i in range(len(PROMPTS)):
        a, b = ref.ours[i], bat.ours[i]
        pos = next((j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None)
        upto = (NEW_TOKENS - 1 if pos is None else pos) + 1
        diff = (bat.our_logits[i][:upto] - ref.our_logits[i][:upto]).abs()
        sq_sum += float((diff.double() ** 2).sum())
        count += diff.numel()
        per_prompt.append({"prompt": i, "outputs_diverge_at": pos,
                           "max_abs_logit_diff": diff.max().item()})
    return {
        "dtype": ref.dtype,
        "reference_run": ref.report_dir.name,
        "paged_batched_run": bat.report_dir.name,
        "identical_sequences": sum(r["outputs_diverge_at"] is None for r in per_prompt),
        "max_abs_logit_diff": max(r["max_abs_logit_diff"] for r in per_prompt),
        "rms_logit_diff": math.sqrt(sq_sum / count),
        "prompts": per_prompt,
    }


def _write_backend_comparison(gens: dict[str, Generation], variant: str) -> dict:
    report = compare_backends(gens["reference"], gens[variant])
    path = gens[variant].report_dir / "backend_comparison.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n{report['dtype']} {variant} vs reference: identical sequences "
          f"{report['identical_sequences']}/{len(PROMPTS)}, max |logit diff| "
          f"{report['max_abs_logit_diff']:.4g}, RMS {report['rms_logit_diff']:.4g}; {path}")
    return report


@pytest.fixture(scope="module")
def fp16() -> dict[str, Generation]:
    return _generate_all("float16")


@pytest.fixture(scope="module")
def fp32() -> dict[str, Generation]:
    return _generate_all("float32")


@pytest.mark.parametrize("backend", BACKENDS)
def test_engine_matches_hf_greedy_fp16(fp16: dict[str, Generation], backend: str) -> None:
    check_against_hf(fp16[backend])


@pytest.mark.parametrize("backend", BACKENDS)
def test_engine_matches_hf_greedy_fp32(fp32: dict[str, Generation], backend: str) -> None:
    check_against_hf(fp32[backend])


@pytest.mark.parametrize("variant", ["paged_batched", "paged_batched_efficient"])
def test_batched_logits_match_reference_fp32(fp32: dict[str, Generation], variant: str) -> None:
    report = _write_backend_comparison(fp32, variant)
    assert fp32[variant].attention_backend == variant
    assert report["max_abs_logit_diff"] <= MAX_BACKEND_LOGIT_DIFF, report["max_abs_logit_diff"]


@pytest.mark.parametrize("variant", ["paged_batched", "paged_batched_efficient"])
def test_batched_vs_reference_fp16_is_recorded(fp16: dict[str, Generation], variant: str) -> None:
    """Diagnostic only: float16 differences between the backends are written, not asserted."""
    report = _write_backend_comparison(fp16, variant)
    assert fp16[variant].attention_backend == variant
    assert math.isfinite(report["max_abs_logit_diff"])


@pytest.mark.parametrize("backend", BACKENDS)
def test_engine_one_prompt_at_a_time_matches_hf_fp16(fp16: dict[str, Generation],
                                                    backend: str) -> None:
    """Regression guard, in addition to (not instead of) the batched float16 gate above.

    With max_num_seqs = 1 every matmul has the same shape as HF's one-prompt generate, so the
    engine should reproduce HF's float16 tokens (diagnosis run 20261204T084828Z: 32/32). The
    batched gate differs because float16 matmul results depend on the batch size."""
    base = fp16[backend]
    prompts = _tokenized_prompts()
    name, ours, logits = _engine_generate("float16", backend, prompts, max_num_seqs=1)
    gen = Generation(dtype="float16", backend=backend, attention_backend=name, ours=ours,
                     hf_ids=base.hf_ids, our_logits=logits, hf_logits=base.hf_logits,
                     max_num_seqs=1)
    gen.rows = [compare_prompt(gen, i) for i in range(len(PROMPTS))]
    gen.report_dir = write_report(gen, gen.rows)
    check_against_hf(gen)
