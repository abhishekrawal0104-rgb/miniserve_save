"""Sampler: greedy, forced (with log-probs), seeded temperature/top-p."""

from __future__ import annotations

import pytest
import torch

from miniserve.sampling import Sampler, SamplingParams
from miniserve.scheduler.request import Request


def _req(rid: str, sampling: SamplingParams | None = None, forced: list[int] | None = None):
    return Request(
        request_id=rid,
        prompt_ids=[1],
        max_new_tokens=4,
        sampling=sampling or SamplingParams(),
        forced_output_ids=forced,
    )


def test_greedy_is_argmax() -> None:
    logits = torch.tensor([[0.1, 2.0, -1.0], [3.0, 0.0, 2.9]])
    out = Sampler().sample(logits, [_req("a"), _req("b")])
    assert out == {"a": (1, None), "b": (0, None)}


def test_forced_returns_forced_token_and_exact_logprob() -> None:
    logits = torch.tensor([[0.1, 2.0, -1.0]])
    r = _req("a", forced=[2, 0])
    token, logprob = Sampler().sample(logits, [r])["a"]
    assert token == 2
    assert logprob == pytest.approx(torch.log_softmax(logits[0], -1)[2].item(), abs=1e-7)
    r.output_ids.append(2)
    token, _ = Sampler().sample(logits, [r])["a"]
    assert token == 0  # next forced id, regardless of the argmax


def test_seeded_sampling_is_reproducible_and_varies() -> None:
    logits = torch.zeros(1, 50)
    params = SamplingParams(temperature=1.0, seed=123)

    def draw(sampler: Sampler, rid: str) -> list[int]:
        r = _req(rid, params)
        tokens = []
        for _ in range(20):
            tokens.append(sampler.sample(logits, [r])[rid][0])
            r.output_ids.append(tokens[-1])
        return tokens

    a = draw(Sampler(), "x")
    b = draw(Sampler(), "x")
    assert a == b
    assert len(set(a)) > 1


def test_tiny_top_p_equals_greedy() -> None:
    logits = torch.randn(1, 100, generator=torch.Generator().manual_seed(0))
    r = _req("a", SamplingParams(temperature=1.0, top_p=1e-6, seed=0))
    assert Sampler().sample(logits, [r])["a"][0] == int(logits.argmax())


def test_top_p_never_samples_outside_the_nucleus() -> None:
    logits = torch.tensor([[5.0, 4.0, -10.0, -10.0]])  # top-2 hold ~all of the mass
    sampler = Sampler()
    r = _req("a", SamplingParams(temperature=1.0, top_p=0.9, seed=1))
    seen = set()
    for _ in range(50):
        token = sampler.sample(logits, [r])["a"][0]
        r.output_ids.append(token)
        seen.add(token)
    assert seen <= {0, 1}


@pytest.mark.parametrize("bad", [dict(temperature=-1.0), dict(top_p=0.0), dict(top_p=1.5)])
def test_invalid_params(bad: dict) -> None:
    with pytest.raises(ValueError):
        SamplingParams(**bad)


def test_release_drops_generator_state() -> None:
    sampler = Sampler()
    r = _req("a", SamplingParams(temperature=1.0, seed=3))
    sampler.sample(torch.zeros(1, 5), [r])
    assert "a" in sampler._generators
    sampler.release("a")
    assert "a" not in sampler._generators


# ------------------------------------------------------------------ batched sampler (Part B)


def _per_row(logits: torch.Tensor, reqs) -> dict:
    """The original one-row-at-a-time semantics, as the oracle."""
    out = {}
    for i, r in enumerate(reqs):
        if r.forced_output_ids is not None:
            tok = r.forced_output_ids[len(r.output_ids)]
            out[r.request_id] = (tok, torch.log_softmax(logits[i].float(), -1)[tok].item())
        elif r.sampling.greedy:
            out[r.request_id] = (int(logits[i].argmax()), None)
    return out


def _mixed_batch(n: int = 9, vocab: int = 40):
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(n, vocab, generator=g) * 4
    logits[2, 5] = logits[2, 7] = logits[2].max() + 1  # exact tie: the first index must win
    reqs = []
    for i in range(n):
        if i % 3 == 0:
            r = _req(f"f{i}", forced=list(range(i, i + 4)))  # max_new_tokens is 4
            r.output_ids.extend(range(i % 4))  # forced requests at different positions
        elif i % 3 == 1:
            r = _req(f"g{i}")
        else:
            r = _req(f"t{i}", sampling=SamplingParams(temperature=0.0))
        reqs.append(r)
    return logits, reqs


def test_mixed_batch_equals_the_per_row_semantics() -> None:
    logits, reqs = _mixed_batch()
    got = Sampler().sample(logits, reqs)
    want = _per_row(logits, reqs)
    assert got.keys() == want.keys()
    for rid, (tok, lp) in want.items():
        assert got[rid][0] == tok
        if lp is None:
            assert got[rid][1] is None
        else:
            assert got[rid][1] == pytest.approx(lp, abs=1e-6)
    assert got["t2"][0] == 5  # exact tie resolved to the lower index, as torch.argmax does


def test_each_row_is_independent_of_the_rest_of_the_batch() -> None:
    logits, reqs = _mixed_batch()
    batch = Sampler().sample(logits, reqs)
    for i, r in enumerate(reqs):
        alone = Sampler().sample(logits[i : i + 1], [r])[r.request_id]
        assert alone[0] == batch[r.request_id][0]
        if alone[1] is not None:
            assert alone[1] == pytest.approx(batch[r.request_id][1], abs=1e-6)


def test_sampled_rows_keep_their_seeded_streams_in_a_mixed_batch() -> None:
    logits = torch.zeros(3, 50)
    reqs = [_req("f", forced=[4]), _req("s", sampling=SamplingParams(temperature=1.0, seed=7)),
            _req("g")]
    mixed = Sampler().sample(logits, reqs)["s"][0]
    alone = Sampler().sample(logits[1:2], [_req("s", SamplingParams(temperature=1.0, seed=7))])
    assert mixed == alone["s"][0]


def test_host_transfers_do_not_grow_with_the_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each .item()/.tolist() waits for the device; a step must need at most two of them
    (one for greedy ids, one for forced log-probs), however many requests it holds."""
    calls = 0
    real_item, real_tolist = torch.Tensor.item, torch.Tensor.tolist

    def counting(real):
        def f(self, *a, **k):
            nonlocal calls
            calls += 1
            return real(self, *a, **k)
        return f

    monkeypatch.setattr(torch.Tensor, "item", counting(real_item))
    monkeypatch.setattr(torch.Tensor, "tolist", counting(real_tolist))
    for n in (3, 30):
        logits, reqs = _mixed_batch(n=n)
        calls = 0
        Sampler().sample(logits, reqs)
        assert calls <= 2, f"{calls} host transfers for {n} requests"


def test_all_forced_batch_skips_the_greedy_argmax() -> None:
    logits = torch.randn(4, 10)
    reqs = [_req(f"f{i}", forced=[i, 1]) for i in range(4)]
    got = Sampler().sample(logits, reqs)
    assert [got[f"f{i}"][0] for i in range(4)] == [0, 1, 2, 3]
