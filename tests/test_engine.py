"""Phase 1C acceptance: LLMEngine against transformers on tiny models (CPU, float32).

- greedy outputs equal ``transformers.generate`` for 20 prompts across batch sizes and token
  budgets that force chunked prefill;
- outputs are unchanged when a tiny KV pool forces preemption;
- forced decoding emits exactly the forced ids with transformers' log-probs;
- timestamps are ordered, all blocks are freed, steps.jsonl is written.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM

from miniserve.config import EngineConfig, SchedulerConfig
from miniserve.engine import LLMEngine
from miniserve.models.loader import load_model
from miniserve.scheduler.request import RequestStatus
from miniserve.utils.runs import JsonlWriter, read_jsonl

N_PROMPTS, MAX_NEW, VOCAB = 20, 16, 512
ARCHS = ["tiny_llama_dir", "tiny_qwen2_dir"]


def _prompts() -> list[list[int]]:
    g = torch.Generator().manual_seed(42)
    lengths = torch.randint(1, 41, (N_PROMPTS,), generator=g).tolist()
    return [torch.randint(0, VOCAB, (n,), generator=g).tolist() for n in lengths]


PROMPTS = _prompts()


@pytest.fixture(scope="module")
def hf_greedy(request: pytest.FixtureRequest) -> dict[str, list[list[int]]]:
    """transformers.generate greedy continuations, one prompt at a time, per architecture."""
    refs = {}
    for fixture in ARCHS:
        model_dir = request.getfixturevalue(fixture)
        hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
        outs = []
        for ids in PROMPTS:
            with torch.no_grad():
                gen = hf.generate(
                    torch.tensor([ids]),
                    attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                    max_new_tokens=MAX_NEW,
                    min_new_tokens=MAX_NEW,  # never stop early on EOS
                    do_sample=False,
                    pad_token_id=0,
                )
            outs.append(gen[0, len(ids) :].tolist())
        refs[fixture] = outs
    return refs


def _engine(
    model_dir: Path, *, max_num_seqs: int, budget: int, num_blocks: int = 256,
    block_size: int = 4, step_trace: JsonlWriter | None = None,
) -> LLMEngine:
    cfg = EngineConfig(
        model=str(model_dir),
        dtype="float32",
        device="cpu",
        block_size=block_size,
        scheduler=SchedulerConfig(max_num_seqs=max_num_seqs, max_num_batched_tokens=budget),
    )
    model = load_model(model_dir, dtype=torch.float32, device="cpu").eval()
    return LLMEngine(model, cfg, num_blocks=num_blocks, step_trace=step_trace)


def _run_greedy(engine: LLMEngine) -> list[list[int]]:
    reqs = [engine.add_request(ids, max_new_tokens=MAX_NEW) for ids in PROMPTS]
    engine.run_until_complete()
    assert all(r.status is RequestStatus.FINISHED for r in reqs)
    return [r.output_ids for r in reqs]


@pytest.mark.parametrize("fixture", ARCHS)
@pytest.mark.parametrize(
    ("max_num_seqs", "budget"),
    [
        (1, 8),
        pytest.param(1, 32, marks=pytest.mark.slow),
        pytest.param(4, 8, marks=pytest.mark.slow),
        pytest.param(4, 32, marks=pytest.mark.slow),
        pytest.param(16, 16, marks=pytest.mark.slow),
        (16, 32),
    ],
)
def test_greedy_matches_transformers_generate(
    fixture: str, max_num_seqs: int, budget: int, hf_greedy, request: pytest.FixtureRequest
) -> None:
    engine = _engine(request.getfixturevalue(fixture), max_num_seqs=max_num_seqs, budget=budget)
    got = _run_greedy(engine)
    mismatches = [i for i, (a, b) in enumerate(zip(got, hf_greedy[fixture], strict=True)) if a != b]
    assert not mismatches, f"prompts {mismatches} differ from transformers.generate"
    assert engine.block_manager.num_free_blocks() == engine.num_blocks


@pytest.mark.parametrize("fixture", ARCHS)
def test_preemption_leaves_outputs_unchanged(
    fixture: str, hf_greedy, request: pytest.FixtureRequest
) -> None:
    # 16 blocks x 4 tokens = 64 slots; the longest request needs 40 + 15 = 55 slots alone.
    engine = _engine(
        request.getfixturevalue(fixture), max_num_seqs=4, budget=32, num_blocks=16
    )
    reqs = [engine.add_request(ids, max_new_tokens=MAX_NEW) for ids in PROMPTS]
    engine.run_until_complete()
    assert sum(r.num_preemptions for r in reqs) > 0, "the test must actually preempt"
    assert [r.output_ids for r in reqs] == hf_greedy[fixture]
    assert engine.block_manager.num_free_blocks() == 16


@pytest.mark.parametrize("fixture", ARCHS)
@pytest.mark.parametrize("num_blocks", [256, 14])  # roomy, and tight enough to preempt
def test_forced_decoding_emits_forced_ids_with_transformers_logprobs(
    fixture: str, num_blocks: int, request: pytest.FixtureRequest
) -> None:
    model_dir = request.getfixturevalue(fixture)
    hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    engine = _engine(model_dir, max_num_seqs=4, budget=16, num_blocks=num_blocks)
    g = torch.Generator().manual_seed(7)
    cases = []
    for ids in PROMPTS[:6]:
        forced = torch.randint(0, VOCAB, (10,), generator=g).tolist()
        cases.append((ids, forced, engine.add_request(ids, forced_output_ids=forced)))
    engine.run_until_complete()

    for ids, forced, req in cases:
        assert req.output_ids == forced
        assert req.finish_reason == "forced_done"
        with torch.no_grad():
            logits = hf(torch.tensor([ids + forced])).logits[0]
        logprobs = torch.log_softmax(logits.float(), -1)
        want = [logprobs[len(ids) - 1 + i, tok].item() for i, tok in enumerate(forced)]
        torch.testing.assert_close(
            torch.tensor(req.output_logprobs), torch.tensor(want), rtol=0, atol=1e-4
        )


def test_timestamps_ordered_and_steps_trace(tiny_llama_dir: Path, tmp_path: Path) -> None:
    trace_path = tmp_path / "steps.jsonl"
    with JsonlWriter(trace_path) as trace:
        engine = _engine(tiny_llama_dir, max_num_seqs=4, budget=8, step_trace=trace)
        reqs = [engine.add_request(ids, max_new_tokens=4) for ids in PROMPTS[:5]]
        engine.run_until_complete()

    for r in reqs:
        assert r.arrival_ts <= r.first_scheduled_ts <= r.first_token_ts <= r.finish_ts
        assert len(r.output_ids) == 4 and r.finish_reason == "length"
    rows = read_jsonl(trace_path)
    assert rows and rows[0]["step"] == 0
    expected_keys = {
        "step", "start_ms", "end_ms", "step_ms", "num_prefill_tokens", "num_decode_tokens",
        "num_prefill_seqs", "num_decode_seqs", "decode_context_tokens", "num_running",
        "num_waiting", "num_preempted", "num_finished", "num_free_blocks",
    }
    assert all(set(row) == expected_keys for row in rows)
    assert all(row["num_prefill_tokens"] + row["num_decode_tokens"] <= 8 for row in rows)
    assert sum(row["num_finished"] for row in rows) == 5


def test_engine_rejects_unimplemented_backend_and_dtype_mismatch(tiny_llama_dir: Path) -> None:
    model = load_model(tiny_llama_dir, dtype=torch.float32, device="cpu")
    cfg = EngineConfig(model="x", dtype="float32", device="cpu", attention_backend="triton")
    with pytest.raises(NotImplementedError, match="triton"):
        LLMEngine(model, cfg, num_blocks=8)
    cfg = EngineConfig(model="x", dtype="float16", device="cpu")
    with pytest.raises(ValueError, match="dtype"):
        LLMEngine(model, cfg, num_blocks=8)


def test_from_config_needs_kv_budget_on_cpu(tiny_llama_dir: Path) -> None:
    cfg = EngineConfig(model=str(tiny_llama_dir), dtype="float32", device="cpu")
    with pytest.raises(ValueError, match="kv_budget_bytes"):
        LLMEngine.from_config(cfg)
    cfg = EngineConfig(
        model=str(tiny_llama_dir), dtype="float32", device="cpu", kv_budget_bytes=1 << 20
    )
    engine = LLMEngine.from_config(cfg)
    assert engine.num_blocks == (1 << 20) // (2 * 2 * 16 * 2 * 16 * 4)
    assert engine.attention_backend == "paged_reference"
