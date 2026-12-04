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
