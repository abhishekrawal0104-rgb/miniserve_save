"""Turning aligned items into requests (ARCHITECTURE §8.3) and online workloads.

Documents: consecutive aligned sentences from one article (or, when the source has no article
ids, consecutive sentences in file order). Prompt = the first ``p`` sentences in language L;
forced output = the next ``q`` sentences in L. The English versions of the same sentences give
the EEW counts, so every language is measured on identical content.

Raw completion mode, no chat template. The output is tokenized as a continuation of the prompt
(with a leading space).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import groupby

from miniserve.bench.data import ENGLISH, ParallelItem
from miniserve.bench.units import content_counts, eew

Tokenize = Callable[[str], list[int]]


@dataclass(frozen=True)
class DocSpec:
    doc_id: str
    prompt_items: tuple[str, ...]
    output_items: tuple[str, ...]


@dataclass(frozen=True)
class WorkItem:
    work_id: str
    doc_id: str
    lang: str
    prompt_ids: list[int]
    forced_ids: list[int]
    eew_in: int
    eew_out: int
    native_words_out: int
    chars_out: int
    client_id: str = "default"

    @property
    def n_prompt(self) -> int:
        return len(self.prompt_ids)

    @property
    def n_out(self) -> int:
        return len(self.forced_ids)


@dataclass(frozen=True)
class OnlineItem:
    arrival_ms: float  # offset from the start of the run
    work: WorkItem


def build_documents(
    items: Sequence[ParallelItem], p: int, q: int, max_docs: int | None = None
) -> tuple[list[DocSpec], str]:
    """Non-overlapping windows of p + q sentences that never cross an article boundary."""
    has_articles = all(it.doc_id is not None for it in items)
    grouping = "article" if has_articles else "consecutive"
    groups = (
        [list(g) for _, g in groupby(items, key=lambda it: it.doc_id)]
        if has_articles
        else [list(items)]
    )
    size = p + q
    docs: list[DocSpec] = []
    for group in groups:
        for start in range(0, len(group) - size + 1, size):
            window = [it.item_id for it in group[start : start + size]]
            docs.append(DocSpec(f"{window[0]}+{size}", tuple(window[:p]), tuple(window[p:])))
            if max_docs is not None and len(docs) == max_docs:
                return docs, grouping
    return docs, grouping


def build_requests(
    docs: Sequence[DocSpec], items: dict[str, ParallelItem], lang: str, tokenize: Tokenize
) -> list[WorkItem]:
    out = []
    for d in docs:
        prompt_text = " ".join(items[i].texts[lang] for i in d.prompt_items)
        output_text = " ".join(items[i].texts[lang] for i in d.output_items)
        counts = content_counts(output_text)
        out.append(
            WorkItem(
                work_id=f"{d.doc_id}:{lang}",
                doc_id=d.doc_id,
                lang=lang,
                prompt_ids=tokenize(prompt_text),
                forced_ids=tokenize(" " + output_text),
                eew_in=sum(eew(items[i].texts[ENGLISH]) for i in d.prompt_items),
                eew_out=sum(eew(items[i].texts[ENGLISH]) for i in d.output_items),
                native_words_out=counts["native_words"],
                chars_out=counts["chars"],
            )
        )
    return out


def poisson_arrivals(n: int, rate_per_s: float, seed: int) -> list[float]:
    """Arrival times (ms) of a Poisson process: exponential gaps with mean 1000 / rate."""
    if rate_per_s <= 0:
        raise ValueError("rate_per_s must be > 0")
    rng = random.Random(seed)
    t, out = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate_per_s) * 1000.0
        out.append(t)
    return out


def build_online_workload(
    requests_by_lang: dict[str, list[WorkItem]],
    *,
    mix: dict[str, float],
    n_requests: int,
    rate_per_s: float,
    clients_per_lang: int,
    seed: int,
) -> list[OnlineItem]:
    """Poisson arrivals; each arrival picks a language by ``mix``, a client of that language and
    a document (with replacement). Work ids are made unique per arrival."""
    langs = sorted(mix)
    if not langs or any(lang not in requests_by_lang for lang in langs):
        raise ValueError("every language in mix needs requests")
    rng = random.Random(seed)
    arrivals = poisson_arrivals(n_requests, rate_per_s, seed)
    weights = [mix[lang] for lang in langs]
    out = []
    for k, t in enumerate(arrivals):
        lang = rng.choices(langs, weights)[0]
        base = rng.choice(requests_by_lang[lang])
        client = f"{lang}-{rng.randrange(clients_per_lang):02d}"
        work = replace(base, work_id=f"{base.work_id}@{k}", client_id=client)
        out.append(OnlineItem(t, work))
    return out
