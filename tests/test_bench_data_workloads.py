"""bench.data (parsers on fake files in the real formats; no network) and bench.workloads."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pytest

from miniserve.bench.data import (
    SOURCES,
    DataError,
    ParallelItem,
    load_parallel,
    parse_flores_plus,
    parse_indicgenbench,
)
from miniserve.bench.workloads import (
    build_documents,
    build_online_workload,
    build_requests,
    poisson_arrivals,
)

# ----------------------------------------------------------------------------- fake files


def _flores_file(path: Path, rows: list[tuple[int, str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for i, text, url in rows:
            fh.write(json.dumps({"id": i, "text": text, "url": url, "iso_639_3": "x"}) + "\n")
    return path


def _igb_file(path: Path, pairs: list[tuple[str, str]], lang: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    examples = [
        {"source": s, "target": t, "lang": lang, "translation_direction": "enxx"} for s, t in pairs
    ]
    path.write_text(json.dumps({"canary": "c", "examples": examples}), encoding="utf-8")
    return path


ENG = ["one two three", "four five", "six", "seven eight", "nine ten eleven", "twelve"]


def test_parse_flores_plus_aligns_ids_and_keeps_articles(tmp_path: Path) -> None:
    urls = ["u1", "u1", "u1", "u2", "u2", "u2"]
    rows = [(i, t, u) for i, (t, u) in enumerate(zip(ENG, urls, strict=True))]
    eng = _flores_file(tmp_path / "eng.jsonl", rows)
    hin = _flores_file(tmp_path / "hin.jsonl", [(i, f"h{i}", u) for i, u in enumerate(urls)])
    items = parse_flores_plus({"eng_Latn": eng, "hin_Deva": hin}, split="devtest")
    assert [it.item_id for it in items] == [f"flores_plus:devtest:{i}" for i in range(6)]
    assert [it.doc_id for it in items] == urls
    assert items[1].texts == {"eng_Latn": "four five", "hin_Deva": "h1"}


def test_parse_flores_plus_rejects_misaligned_ids(tmp_path: Path) -> None:
    eng = _flores_file(tmp_path / "eng.jsonl", [(0, "a", "u"), (1, "b", "u")])
    hin = _flores_file(tmp_path / "hin.jsonl", [(0, "a", "u"), (2, "b", "u")])
    with pytest.raises(DataError, match="ids"):
        parse_flores_plus({"eng_Latn": eng, "hin_Deva": hin}, split="devtest")


def test_parse_indicgenbench_checks_english_alignment(tmp_path: Path) -> None:
    hi = _igb_file(tmp_path / "flores_en_hi_test.json", [(e, f"h-{e}") for e in ENG], "hi")
    bn = _igb_file(tmp_path / "flores_en_bn_test.json", [(e, f"b-{e}") for e in ENG], "bn")
    items = parse_indicgenbench({"hi": hi, "bn": bn}, split="test")
    assert len(items) == 6 and items[0].doc_id is None
    assert items[2].texts == {"eng_Latn": "six", "hin_Deva": "h-six", "ben_Beng": "b-six"}
    assert items[2].item_id == "indicgenbench_flores_in:test:2"

    bad = _igb_file(tmp_path / "flores_en_ta_test.json", [("x", "t")] * 6, "ta")
    with pytest.raises(DataError, match="English"):
        parse_indicgenbench({"hi": hi, "ta": bad}, split="test")
    with pytest.raises(DataError, match="en->hi"):
        parse_indicgenbench({"bn": bn}, split="test")


def test_parse_indicgenbench_joins_shuffled_files_on_the_english_sentence(tmp_path: Path) -> None:
    """The real files each shuffle the same English sentences differently."""
    hi = _igb_file(tmp_path / "flores_en_hi_test.json", [(e, f"h-{e}") for e in ENG], "hi")
    shuffled = ENG[3:] + ENG[:3]
    bn = _igb_file(tmp_path / "flores_en_bn_test.json", [(e, f"b-{e}") for e in shuffled], "bn")
    items = parse_indicgenbench({"bn": bn, "hi": hi}, split="test")
    assert [it.texts["eng_Latn"] for it in items] == ENG  # en->hi order fixes the ids
    for it in items:
        en = it.texts["eng_Latn"]
        assert it.texts == {"eng_Latn": en, "hin_Deva": f"h-{en}", "ben_Beng": f"b-{en}"}
    dup = _igb_file(tmp_path / "flores_en_ta_test.json",
                    [(e, "t") for e in ENG[:5] + ENG[:1]], "ta")
    with pytest.raises(DataError, match="unique"):
        parse_indicgenbench({"hi": hi, "ta": dup}, split="test")


def test_load_parallel_uses_local_copy_under_data_dir(tmp_path: Path) -> None:
    src = SOURCES["indicgenbench_flores_in"]
    local = tmp_path / "indicgenbench_flores_in" / src.revision[:12]
    _igb_file(local / "flores_en_hi_test.json", [(e, f"h-{e}") for e in ENG], "hi")
    items = load_parallel(
        "indicgenbench_flores_in", "test", ["eng_Latn"], data_dir=tmp_path, download=False
    )
    assert [it.texts for it in items][0] == {"eng_Latn": "one two three"}
    with pytest.raises(DataError, match="not found"):
        load_parallel("indicgenbench_flores_in", "dev", ["eng_Latn"], data_dir=tmp_path,
                      download=False)


def test_in22_gen_is_explicitly_not_implemented(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="IN22"):
        load_parallel("in22_gen", "test", ["eng_Latn"], data_dir=tmp_path, download=False)


# ----------------------------------------------------------------------------- workloads


def _items(doc_ids: list[str | None]) -> list[ParallelItem]:
    return [
        ParallelItem(f"s:{i}", d, {"eng_Latn": ENG[i % 6], "hin_Deva": f"ह{i} श{i}"})
        for i, d in enumerate(doc_ids)
    ]


def test_documents_never_mix_articles() -> None:
    items = _items(["a"] * 4 + ["b"] * 6 + ["c"] * 2)
    docs, grouping = build_documents(items, p=2, q=1)
    assert grouping == "article"
    by_id = {it.item_id: it for it in items}
    for d in docs:
        assert len({by_id[i].doc_id for i in d.prompt_items + d.output_items}) == 1
        assert len(d.prompt_items) == 2 and len(d.output_items) == 1
    assert len(docs) == 1 + 2 + 0  # a: 4 -> 1 doc, b: 6 -> 2 docs, c: 2 -> none


def test_documents_consecutive_when_no_article_ids() -> None:
    docs, grouping = build_documents(_items([None] * 7), p=2, q=1, max_docs=2)
    assert grouping == "consecutive" and len(docs) == 2
    assert docs[1].prompt_items == ("s:3", "s:4") and docs[1].output_items == ("s:5",)


def test_build_requests_tokenizes_prompt_and_output_with_eew() -> None:
    items = _items([None] * 3)
    docs, _ = build_documents(items, p=2, q=1)
    calls = []

    def tok(text: str) -> list[int]:
        calls.append(text)
        return list(range(len(text.split())))

    (req,) = build_requests(docs, {i.item_id: i for i in items}, "hin_Deva", tok)
    assert req.lang == "hin_Deva" and req.doc_id == docs[0].doc_id
    assert req.eew_in == 3 + 2 and req.eew_out == 1  # English words of the same items
    assert calls == ["ह0 श0 ह1 श1", " ह2 श2"]  # output is a continuation: leading space
    assert req.n_prompt == 4 and req.n_out == 2
    assert req.native_words_out == 2 and req.chars_out == len("ह2 श2")


def test_poisson_arrivals_are_seeded_and_have_the_right_rate() -> None:
    a = poisson_arrivals(4000, rate_per_s=20.0, seed=1)
    assert a == poisson_arrivals(4000, rate_per_s=20.0, seed=1)
    assert a != poisson_arrivals(4000, rate_per_s=20.0, seed=2)
    assert all(x < y for x, y in zip(a, a[1:], strict=False))
    gaps = [y - x for x, y in zip([0.0] + a[:-1], a, strict=True)]
    assert statistics.mean(gaps) == pytest.approx(50.0, rel=0.05)  # 1000 ms / 20


def test_online_workload_mix_and_clients() -> None:
    items = _items([None] * 30)
    docs, _ = build_documents(items, p=2, q=1)
    by_id = {i.item_id: i for i in items}
    reqs = {
        lang: build_requests(docs, by_id, lang, lambda t: [1] * len(t.split()))
        for lang in ("eng_Latn", "hin_Deva")
    }
    wl = build_online_workload(
        reqs, mix={"eng_Latn": 0.8, "hin_Deva": 0.2}, n_requests=2000, rate_per_s=10.0,
        clients_per_lang=5, seed=3,
    )
    assert wl == build_online_workload(
        reqs, mix={"eng_Latn": 0.8, "hin_Deva": 0.2}, n_requests=2000, rate_per_s=10.0,
        clients_per_lang=5, seed=3,
    )
    share_hi = sum(w.work.lang == "hin_Deva" for w in wl) / len(wl)
    assert share_hi == pytest.approx(0.2, abs=0.03)
    assert {w.work.client_id for w in wl if w.work.lang == "hin_Deva"} <= {
        f"hin_Deva-{k:02d}" for k in range(5)
    }
    assert len({w.work.work_id for w in wl}) == len(wl), "online work ids must be unique"
    assert not math.isnan(wl[-1].arrival_ms)


def test_load_parallel_normalises_unicode_after_alignment(tmp_path: Path) -> None:
    """Bengali YYA (U+09DF) is a composition exclusion: NFC stores it as YA + NUKTA. Sources
    differ in which form they use; the loader makes every text NFC unless asked not to."""
    import unicodedata

    raw = "য়া"  # composed YYA + AA sign, as some sources store it
    src = SOURCES["indicgenbench_flores_in"]
    local = tmp_path / "indicgenbench_flores_in" / src.revision[:12]
    _igb_file(local / "flores_en_hi_test.json", [(e, f"h-{e}") for e in ENG], "hi")
    _igb_file(local / "flores_en_bn_test.json", [(e, raw) for e in ENG], "bn")
    langs = ["eng_Latn", "ben_Beng"]
    nfc = load_parallel("indicgenbench_flores_in", "test", langs, data_dir=tmp_path,
                        download=False)
    assert nfc[0].texts["ben_Beng"] == unicodedata.normalize("NFC", raw) != raw
    kept = load_parallel("indicgenbench_flores_in", "test", langs, data_dir=tmp_path,
                         download=False, normalization="none")
    assert kept[0].texts["ben_Beng"] == raw
    with pytest.raises(DataError, match="normalization"):
        load_parallel("indicgenbench_flores_in", "test", langs, data_dir=tmp_path,
                      download=False, normalization="NFKC")
