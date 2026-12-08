"""Diagnose the float16 engine-vs-HF gate (28/32 for both backends, bar 31/32) on the GPU.

    python scripts/diagnose_fp16.py           # writes results/fp16_diagnosis/<run_id>/

Same 32 prompts, model, greedy settings and 64 tokens as tests/test_gpu_engine.py. Measures:

1. Noise floor: HF float16 against HF float16 run another valid way (eager attention; all
   prompts in one left-padded batch). If HF cannot reach 31/32 against itself, the gate
   measures float16 rounding, not a bug.
2. Variants of MiniServe float16 against HF float16 (identical sequences, first divergences):
   reference; paged_batched; paged_batched one prompt at a time; paged_batched with attention
   computed in float32; paged_batched with SDPA's memory-efficient kernel forced.
3. Accuracy against float32: every system's float16 logits compared with float32 HF logits on
   the same tokens (teacher forcing), i.e. how far each implementation is from the float32
   answer, not from each other.
4. Every divergence from HF: top-5 candidates of both sides, both float16 gaps, and the float32
   gap between the two tokens (is it a genuine near-tie?).
5. Which SDPA kernels accept MiniServe's decode/chunk shapes on this GPU (with the reasons).

Variants 2c/2d patch the attention call inside this process only; no library code changes.
Outputs hold prompt indices, token ids and numbers, never prompt text.
"""

from __future__ import annotations

import json
import logging
import math
import sys
import warnings
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from tests.test_gpu_engine import CONFIG, KV_BUDGET_BYTES, NEW_TOKENS, PROMPTS  # noqa: E402

from miniserve.utils.runs import create_run  # noqa: E402

logger = logging.getLogger("diagnose_fp16")


# ----------------------------------------------------------------------------- generation


def _model_dir() -> Path:
    from miniserve.models.loader import resolve_model_dir

    spec = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return resolve_model_dir(spec["hf_id"], spec["revision"])


def hf_generate(prompts, dtype, attn: str = "sdpa", batched: bool = False):
    """(ids, logits) per prompt from transformers generate, greedy, EOS ignored."""
    from transformers import AutoModelForCausalLM, GenerationConfig

    hf = AutoModelForCausalLM.from_pretrained(_model_dir(), dtype=dtype,
                                              attn_implementation=attn).to("cuda").eval()
    hf.generation_config = GenerationConfig(pad_token_id=0)
    ids_out, logits_out = [], []
    with torch.no_grad():
        if not batched:
            for ids in prompts:
                x = torch.tensor([ids], device="cuda")
                out = hf.generate(x, attention_mask=torch.ones_like(x), do_sample=False,
                                  max_new_tokens=NEW_TOKENS, output_logits=True,
                                  return_dict_in_generate=True)
                ids_out.append(out.sequences[0, len(ids):].tolist())
                logits_out.append(torch.stack([lg[0].float().cpu() for lg in out.logits]))
        else:
            n = max(len(p) for p in prompts)
            x = torch.tensor([[0] * (n - len(p)) + p for p in prompts], device="cuda")
            mask = torch.tensor([[0] * (n - len(p)) + [1] * len(p) for p in prompts],
                                device="cuda")
            out = hf.generate(x, attention_mask=mask, do_sample=False,
                              max_new_tokens=NEW_TOKENS, output_logits=True,
                              return_dict_in_generate=True)
            for i in range(len(prompts)):
                ids_out.append(out.sequences[i, n:].tolist())
                logits_out.append(torch.stack([lg[i].float().cpu() for lg in out.logits]))
    del hf
    torch.cuda.empty_cache()
    return ids_out, logits_out


def miniserve_generate(prompts, backend: str, max_num_seqs: int = 64):
    """(ids, logits, executed backend) from the engine, float16, the test's settings."""
    from miniserve.config import EngineConfig, SchedulerConfig
    from miniserve.engine import LLMEngine

    spec = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg = EngineConfig(model=spec["hf_id"], revision=spec["revision"], dtype="float16",
                       device="cuda", kv_budget_bytes=KV_BUDGET_BYTES, attention_backend=backend,
                       scheduler=SchedulerConfig(max_num_seqs=max_num_seqs,
                                                 max_num_batched_tokens=512))
    engine = LLMEngine.from_config(cfg)
    recorded: dict[str, list[torch.Tensor]] = defaultdict(list)
    sample = engine.sampler.sample

    def tap(logits, requests):
        for row, req in zip(logits, requests, strict=True):
            recorded[req.request_id].append(row.float().cpu())
        return sample(logits, requests)

    engine.sampler.sample = tap
    reqs = [engine.add_request(p, max_new_tokens=NEW_TOKENS) for p in prompts]
    engine.run_until_complete()
    name = engine.attention_backend
    del engine
    torch.cuda.empty_cache()
    return ([list(r.output_ids) for r in reqs],
            [torch.stack(recorded[r.request_id]) for r in reqs], name)


@contextmanager
def patched_sdpa(mode: str):
    """Inside the batched backend only: run SDPA in float32 ("fp32") or force the
    memory-efficient kernel ("efficient", K/V expanded to the query heads)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from miniserve.attention import batched

    real = batched.F.scaled_dot_product_attention

    def fp32(q, k, v, attn_mask=None, scale=None, enable_gqa=False):
        return real(q.float(), k.float(), v.float(), attn_mask=attn_mask, scale=scale,
                    enable_gqa=enable_gqa).to(q.dtype)

    def efficient(q, k, v, attn_mask=None, scale=None, enable_gqa=False):
        g = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            return real(q, k, v, attn_mask=attn_mask, scale=scale)

    fake = type("F", (), {"scaled_dot_product_attention": staticmethod(
        {"fp32": fp32, "efficient": efficient}[mode])})
    batched.F = fake
    try:
        yield
    finally:
        batched.F = F


# ----------------------------------------------------------------------------- analysis


def first_divergence(a: list[int], b: list[int]) -> int | None:
    return next((j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None)


def compare(ids, logits, base_ids, base_logits) -> dict[str, Any]:
    rows = []
    for i, (a, b) in enumerate(zip(ids, base_ids, strict=True)):
        pos = first_divergence(a, b)
        row: dict[str, Any] = {"prompt": i, "diverged_at": pos}
        if pos is not None:
            la, lb = logits[i][pos], base_logits[i][pos]
            row.update(token=a[pos], base_token=b[pos],
                       gap=(la[a[pos]] - la[b[pos]]).item(),
                       base_gap=(lb[b[pos]] - lb[a[pos]]).item())
        rows.append(row)
    return {"identical": sum(r["diverged_at"] is None for r in rows),
            "divergences": [r for r in rows if r["diverged_at"] is not None]}


def teacher_forced_fp32(prompts, outputs) -> list[torch.Tensor]:
    """float32 HF logits at every generated position, on the given output tokens."""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(_model_dir(), dtype=torch.float32,
                                              attn_implementation="sdpa").to("cuda").eval()
    res = []
    with torch.no_grad():
        for p, o in zip(prompts, outputs, strict=True):
            x = torch.tensor([p + o[:-1]], device="cuda")
            lg = hf(x).logits[0, len(p) - 1 :].float().cpu()  # position t predicts token t+1
            res.append(lg)
    del hf
    torch.cuda.empty_cache()
    return res


def error_vs_fp32(logits16, logits32) -> dict[str, float]:
    diffs = torch.cat([(a - b).abs().flatten() for a, b in zip(logits16, logits32, strict=True)])
    sample = diffs[torch.randint(0, diffs.numel(), (2_000_000,),
                                 generator=torch.Generator().manual_seed(0))]
    top1 = [(a.argmax(-1) == b.argmax(-1)).float().mean().item()
            for a, b in zip(logits16, logits32, strict=True)]
    return {"max_abs": diffs.max().item(), "rms": math.sqrt(float((diffs.double() ** 2).mean())),
            "p99_abs_sampled": torch.quantile(sample.double(), 0.99).item(),
            "argmax_agreement_with_fp32": sum(top1) / len(top1)}


def topk(row: torch.Tensor, k: int = 5) -> list[list[float]]:
    v, i = row.topk(k)
    return [[int(t), float(s)] for s, t in zip(v, i, strict=True)]


def kernel_probe() -> list[dict[str, Any]]:
    """Which SDPA backends accept the batched backend's shapes (float16, CUDA)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    cases = {
        "decode_b64_gqa_boolmask": (64, 14, 2, 1, 150, True),
        "decode_b64_expanded_boolmask": (64, 14, 14, 1, 150, False),
        "chunk_b4_expanded_boolmask": (4, 14, 14, 128, 140, False),
    }
    out = []
    for name, (b, hq, hkv, lq, lk, gqa) in cases.items():
        q = torch.randn(b, hq, lq, 64, device="cuda", dtype=torch.float16)
        k = torch.randn(b, hkv, lk, 64, device="cuda", dtype=torch.float16)
        mask = torch.ones(b, 1, lq, lk, device="cuda", dtype=torch.bool).tril(lk - lq)
        ref = F.scaled_dot_product_attention(q.float(), k.float(), k.float(), attn_mask=mask,
                                             enable_gqa=gqa)
        for backend in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                        SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH):
            row = {"case": name, "backend": backend.name}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    with sdpa_kernel([backend]):
                        o = F.scaled_dot_product_attention(q, k, k, attn_mask=mask,
                                                           enable_gqa=gqa)
                    row.update(ok=True,
                               max_abs_err_vs_fp32=(o.float() - ref).abs().max().item())
                except RuntimeError as exc:
                    row.update(ok=False, error=str(exc).splitlines()[0][:200])
            row["warnings"] = [str(w.message)[:200] for w in caught][:4]
            out.append(row)
    return out


QWEN_LINEARS = {  # (in, out) of Qwen2.5-0.5B's linear layers
    "q_proj": (896, 896), "k_proj": (896, 128), "gate_proj": (896, 4864),
    "down_proj": (4864, 896), "lm_head": (896, 151936),
}


@contextmanager
def reduced_precision_reduction(allowed: bool):
    flag = torch.backends.cuda.matmul
    old = flag.allow_fp16_reduced_precision_reduction
    flag.allow_fp16_reduced_precision_reduction = allowed
    try:
        yield
    finally:
        flag.allow_fp16_reduced_precision_reduction = old


def gemm_batch_probe() -> list[dict[str, Any]]:
    """Does row 0 of a float16 linear layer depend on how many rows share the matmul?
    For each layer shape and batch size M: row 0 of linear(X[:M]) vs linear(X[:1])."""
    g = torch.Generator(device="cuda").manual_seed(0)
    out = []
    for allowed in (True, False):
        with reduced_precision_reduction(allowed):
            for name, (n_in, n_out) in QWEN_LINEARS.items():
                w = torch.randn(n_out, n_in, device="cuda", dtype=torch.float16, generator=g)
                w *= n_in**-0.5
                x = torch.randn(64, n_in, device="cuda", dtype=torch.float16, generator=g)
                alone = F.linear(x[:1], w)
                for m in (2, 4, 16, 32, 64):
                    diff = (F.linear(x[:m], w)[:1] - alone).abs()
                    out.append({"reduced_precision_reduction": allowed, "layer": name, "M": m,
                                "row0_bitwise_equal": bool((diff == 0).all()),
                                "row0_max_abs_diff": diff.max().item()})
    return out


def gemm_experiment(prompts, run, report, save) -> None:
    """Experiment 2: the batch-dependence probe and the gate with reduced-precision
    reductions disabled (an explicit, global PyTorch flag)."""
    report["gemm_batch_probe"] = gemm_batch_probe()
    save()
    systems = {}
    systems["hf_sdpa"] = hf_generate(prompts, torch.float16)
    with reduced_precision_reduction(False):
        systems["hf_sdpa_rpr_off"] = hf_generate(prompts, torch.float16)
        for backend in ("reference", "paged_batched"):
            ids, lg, _ = miniserve_generate(prompts, backend)
            systems[f"miniserve_{backend}_rpr_off"] = (ids, lg)
    report["vs_hf_sdpa"] = {n: compare(*systems[n], *systems["hf_sdpa"])
                            for n in systems if n != "hf_sdpa"}
    report["vs_hf_sdpa_rpr_off"] = {n: compare(*systems[n], *systems["hf_sdpa_rpr_off"])
                                    for n in systems if n.startswith("miniserve")}
    save()


def main() -> Path:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["base", "gemm"], default="base")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("error: CUDA is not available")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(_model_dir())
    prompts = [tok(p)["input_ids"] for p in PROMPTS]
    run = create_run("fp16_diagnosis", {"n_prompts": len(prompts), "new_tokens": NEW_TOKENS,
                                        "dtype": "float16", "reference": "HF sdpa, one prompt",
                                        "experiment": args.experiment},
                     seed=0, dtype="float16", attention_backend="various",
                     results_root=REPO / "results")
    report: dict[str, Any] = {"gpu": torch.cuda.get_device_name(0),
                              "torch": torch.__version__}

    def save() -> None:  # incremental: a later failure keeps what is done
        (run.path / "diagnosis.json").write_text(json.dumps(report, indent=2) + "\n",
                                                 encoding="utf-8")

    if args.experiment == "gemm":
        gemm_experiment(prompts, run, report, save)
        run.finish()
        logger.info("diagnosis written to %s", run.path)
        return run.path
    report["sdpa_kernels"] = kernel_probe()
    save()

    systems: dict[str, tuple[list, list]] = {}
    systems["hf_sdpa"] = hf_generate(prompts, torch.float16)
    systems["hf_eager"] = hf_generate(prompts, torch.float16, attn="eager")
    systems["hf_sdpa_batched_padded"] = hf_generate(prompts, torch.float16, batched=True)
    ms: dict[str, Any] = {}
    for name, kwargs, patch in (
        ("miniserve_reference", {"backend": "reference"}, None),
        ("miniserve_paged_batched", {"backend": "paged_batched"}, None),
        ("miniserve_paged_batched_one_at_a_time", {"backend": "paged_batched",
                                                   "max_num_seqs": 1}, None),
        ("miniserve_paged_batched_attn_fp32", {"backend": "paged_batched"}, "fp32"),
        ("miniserve_paged_batched_attn_efficient", {"backend": "paged_batched"}, "efficient"),
    ):
        try:
            if patch:
                with patched_sdpa(patch):
                    ids, lg, executed = miniserve_generate(prompts, **kwargs)
            else:
                ids, lg, executed = miniserve_generate(prompts, **kwargs)
        except RuntimeError as exc:
            ms[name] = {"error": str(exc).splitlines()[0][:300]}
            logger.warning("%s failed: %s", name, exc)
            continue
        systems[name] = (ids, lg)
        ms[name] = {"executed_backend": executed}
    base_ids, base_lg = systems["hf_sdpa"]
    report["vs_hf_sdpa"] = {name: {**ms.get(name, {}), **compare(ids, lg, base_ids, base_lg)}
                            for name, (ids, lg) in systems.items() if name != "hf_sdpa"}
    save()

    # accuracy against float32 HF, on each system's own tokens; float32 gaps at divergences
    acc = {}
    for name, (ids, lg) in systems.items():
        ref32 = teacher_forced_fp32(prompts, ids)
        acc[name] = error_vs_fp32(lg, ref32)
        if name != "hf_sdpa":
            for d in report["vs_hf_sdpa"][name]["divergences"]:
                i, pos = d["prompt"], d["diverged_at"]
                r32 = ref32[i][pos]  # same prefix as the base up to pos
                d["fp32_gap_base_minus_this"] = (r32[d["base_token"]] - r32[d["token"]]).item()
                d["top5_this"] = topk(lg[i][pos])
                d["top5_base"] = topk(base_lg[i][pos])
                d["top5_fp32"] = topk(r32)
    report["error_vs_fp32_teacher_forced"] = acc
    save()
    run.finish()
    logger.info("diagnosis written to %s", run.path)
    return run.path


if __name__ == "__main__":
    main()
