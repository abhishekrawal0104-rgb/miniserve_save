"""Tokenizer study (P5) on toy data: parity, kappa, CIs, special tokens, fallback data, resume,
the kappa file and the report. No downloads: local byte tokenizers and fake dataset files."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from miniserve.bench import metrics as m
from miniserve.bench.report import write_report
from miniserve.bench.run import main as run_main
from miniserve.bench.schema import SchemaError, validate_summary, validate_token_row
from miniserve.bench.tokenizer_tax import (
    TokenizerAccessError,
    TokenizerRegistry,
    TokenizerSpec,
    TokenizerStudyConfig,
    _complete_units,
    load_counter,
    summarize_tokens,
)
from miniserve.config import ConfigError, from_dict, load_yaml
from miniserve.utils.runs import read_jsonl
from tests.test_bench_runners import ENG, HIN, REPO_ROOT, _fake_igb_data
from tests.tiny_models import save_byte_tokenizer

# ----------------------------------------------------------------------------- metrics


def test_ratio_of_sums_weights_items_by_size() -> None:
    est, lo, hi = m.ratio_of_sums({"a": 2.0, "b": 4.0}, {"a": 1.0, "b": 1.0})
    assert est == 3.0 and 2.0 <= lo <= est <= hi <= 4.0
    # not the mean of per-item ratios: (1/1 + 9/3) / 2 = 2, but 10 / 4 = 2.5
    assert m.ratio_of_sums({"a": 1.0, "b": 9.0}, {"a": 1.0, "b": 3.0})[0] == 2.5
    with pytest.raises(ValueError, match="both"):
        m.ratio_of_sums({"a": 1.0}, {"b": 1.0})
    with pytest.raises(ValueError, match="zero"):
        m.ratio_of_sums({"a": 1.0}, {"a": 0.0})


def _row(tok: str, lang: str, item: str, n: int, eew: int) -> dict:
    return {"tokenizer": tok, "lang": lang, "item_id": item, "n_tokens": n, "eew": eew,
            "native_words": 1, "chars": 3}


def test_summary_matches_hand_computed_values() -> None:
    rows = [
        _row("t", "eng_Latn", "i1", 2, 2), _row("t", "eng_Latn", "i2", 4, 4),
        _row("t", "hin_Deva", "i1", 6, 2), _row("t", "hin_Deva", "i2", 8, 4),
    ]
    s = summarize_tokens(rows, n_boot=200)
    validate_summary(s)
    hin, eng = s["tokenizer_tax"]["t"]["hin_Deva"], s["tokenizer_tax"]["t"]["eng_Latn"]
    assert hin["rho"]["median"] == 2.5 and hin["rho_mean"]["mean"] == 2.5  # ratios 3 and 2
    assert hin["rho_sum"]["value"] == pytest.approx(14 / 6)  # (6 + 8) / (2 + 4)
    assert hin["tokens_per_eew"]["value"] == pytest.approx(14 / 6)
    assert hin["kappa"]["value"] == pytest.approx(6 / 14)  # total EEW / total tokens
    assert hin["kappa_item_median"]["median"] == pytest.approx((2 / 6 + 4 / 8) / 2)
    assert eng["rho"]["median"] == 1.0 and eng["kappa"]["value"] == 1.0
    assert hin["rho"]["n"] == 2


def test_summary_needs_english_and_consistent_duplicates() -> None:
    with pytest.raises(ValueError, match="eng_Latn"):
        summarize_tokens([_row("t", "hin_Deva", "i1", 6, 2)])
    dup_ok = [_row("t", "eng_Latn", "i1", 2, 2)] * 2
    assert summarize_tokens(dup_ok, n_boot=100)["tokenizer_tax"]["t"]["eng_Latn"]["rho"]["n"] == 1
    with pytest.raises(ValueError, match="differ"):
        summarize_tokens([_row("t", "eng_Latn", "i1", 2, 2), _row("t", "eng_Latn", "i1", 3, 2)])


def test_only_complete_units_count_as_done() -> None:
    rows = [_row("a", "eng_Latn", "i1", 1, 1), _row("a", "eng_Latn", "i2", 1, 1),
            _row("a", "hin_Deva", "i1", 1, 1)]
    assert _complete_units(rows, n_items=2) == {("a", "eng_Latn")}


def test_token_rows_are_schema_checked() -> None:
    validate_token_row(_row("t", "hin_Deva", "x:1", 3, 2))
    with pytest.raises(SchemaError):
        validate_token_row({**_row("t", "hin_Deva", "x:1", 3, 2), "text": "a sentence here"})
    with pytest.raises(SchemaError, match="missing"):
        validate_token_row({"tokenizer": "t"})


# ----------------------------------------------------------------------------- tokenizers


def _bos_tokenizer(out_dir: Path) -> Path:
    """The byte tokenizer plus a BOS token that tok(text) adds by default."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {ch: i for i, ch in enumerate(sorted(alphabet))}
    vocab["<s>"] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", vocab["<s>"])])
    PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>").save_pretrained(out_dir)
    return out_dir


@pytest.fixture(scope="module")
def byte_dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    plain = tmp_path_factory.mktemp("bytes")
    save_byte_tokenizer(plain)
    return plain, _bos_tokenizer(tmp_path_factory.mktemp("bytes_bos"))


def test_special_tokens_are_not_counted(byte_dirs: tuple[Path, Path]) -> None:
    from transformers import AutoTokenizer

    plain, bos = byte_dirs
    text = "हिन्दी ok"
    assert len(AutoTokenizer.from_pretrained(bos)(text)["input_ids"]) == len(text.encode()) + 1
    for d in (plain, bos):
        count, info = load_counter(TokenizerSpec(kind="hf", id=str(d)))
        assert count(text) == len(text.encode())  # one token per UTF-8 byte, no BOS
        assert info["kind"] == "hf" and info["vocab_size"] >= 256


def test_tiktoken_counter_uses_ordinary_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    enc = SimpleNamespace(n_vocab=7, encode_ordinary=lambda t: calls.append(t) or [0] * len(t))
    fake = SimpleNamespace(get_encoding=lambda name: enc, __version__="0.0-test")
    monkeypatch.setitem(sys.modules, "tiktoken", fake)
    count, info = load_counter(TokenizerSpec(kind="tiktoken", id="o200k_base"))
    assert count("abc") == 3 and calls == ["abc"]
    assert info == {"kind": "tiktoken", "id": "o200k_base", "vocab_size": 7,
                    "tiktoken_version": "0.0-test"}


def test_gated_tokenizer_without_token_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    spec = TokenizerSpec(kind="hf", id="org/gated-model", revision="abc123", gated=True)
    with pytest.raises(TokenizerAccessError, match="accept the terms"):
        load_counter(spec)


def test_tokenizer_config_rules() -> None:
    with pytest.raises(ConfigError, match="revision"):
        from_dict(TokenizerSpec, {"kind": "hf", "id": "org/model"})
    with pytest.raises(ConfigError, match="revision"):
        from_dict(TokenizerSpec, {"kind": "tiktoken", "id": "o200k_base", "revision": "x"})
    base = {"name": "t", "study": "tokenizer_tax", "tokenizers": ["a"], "langs": ["eng_Latn"]}
    from_dict(TokenizerStudyConfig, base)
    with pytest.raises(ConfigError, match="langs"):
        from_dict(TokenizerStudyConfig, {**base, "langs": ["hin_Deva"]})
    with pytest.raises(ConfigError, match="duplicates"):
        from_dict(TokenizerStudyConfig, {**base, "tokenizers": ["a", "a"]})


def test_p5_config_and_registry_are_consistent() -> None:
    cfg = load_yaml(REPO_ROOT / "configs/experiments/p5_tokenizer_tax.yaml", TokenizerStudyConfig)
    reg = load_yaml(REPO_ROOT / cfg.registry, TokenizerRegistry).tokenizers
    assert set(cfg.tokenizers) <= set(reg)
    assert len(cfg.langs) == 13 and cfg.langs[0] == "eng_Latn"
    assert reg["llama3.2"].gated and reg["gemma3"].gated and not reg["qwen2.5"].gated
    assert all(s.revision and len(s.revision) == 40 for s in reg.values() if s.kind == "hf")


# ----------------------------------------------------------------------------- end to end


def _study(tmp_path: Path, byte_dirs: tuple[Path, Path]) -> Path:
    plain, bos = byte_dirs
    registry = tmp_path / "tokenizers.yaml"
    registry.write_text(yaml.safe_dump({"tokenizers": {
        "bytes": {"kind": "hf", "id": str(plain)},
        "bytes_bos": {"kind": "hf", "id": str(bos)},
    }}), encoding="utf-8")
    cfg = {"name": "tok_study", "study": "tokenizer_tax", "tokenizers": ["bytes", "bytes_bos"],
           "langs": ["eng_Latn", "hin_Deva"], "source": "flores_plus", "split": "devtest",
           "fallback_source": "indicgenbench_flores_in", "fallback_split": "test",
           "registry": str(registry), "kappa_out": str(tmp_path / "calib" / "kappa.yaml"),
           "n_boot": 200}
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_study_end_to_end_with_fallback_resume_and_kappa(
    tmp_path: Path, byte_dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)  # FLORES+ is gated -> fallback data
    _fake_igb_data(tmp_path / "data")
    cfg = _study(tmp_path, byte_dirs)
    common = ["--config", str(cfg), "--results-root", str(tmp_path / "results"),
              "--data-dir", str(tmp_path / "data")]

    run_dir = run_main(common + ["--tokenizers", "bytes"])
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["data_source"] == "indicgenbench_flores_in" and meta["data_split"] == "test"
    assert "gated" in meta["data_fallback_reason"]
    assert meta["data_requested"] == "flores_plus/devtest"
    assert meta["data_normalization"] == "NFC"
    assert meta["tokenizers_pending"] == ["bytes_bos"] and meta["n_items"] == len(ENG)

    run_main(common + ["--resume", str(run_dir)])  # gated access arrived: add the rest
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["tokenizers_pending"] == [] and set(meta["tokenizers"]) == {"bytes", "bytes_bos"}
    rows = read_jsonl(run_dir / "tokens.jsonl")
    assert len(rows) == 2 * 2 * len(ENG)
    texts = {"eng_Latn": ENG, "hin_Deva": HIN}
    for r in rows:  # byte tokenizers: tokens == UTF-8 bytes, BOS excluded
        i = int(r["item_id"].rsplit(":", 1)[1])
        assert r["n_tokens"] == len(texts[r["lang"]][i].encode())
        assert r["eew"] == len(ENG[i].split())

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    kappa = yaml.safe_load((tmp_path / "calib" / "kappa.yaml").read_text(encoding="utf-8"))
    assert kappa == yaml.safe_load((run_dir / "kappa.yaml").read_text(encoding="utf-8"))
    assert kappa["source_run"] == f"tok_study/{meta['run_id']}"
    assert kappa["data"]["data_source"] == "indicgenbench_flores_in"
    assert kappa["data"]["data_normalization"] == "NFC"
    for name in ("bytes", "bytes_bos"):
        for lang in ("eng_Latn", "hin_Deva"):
            assert kappa["kappa"][name][lang] == summary["tokenizer_tax"][name][lang]["kappa"][
                "value"]
    hin_bytes = sum(len(h.encode()) for h in HIN)
    assert kappa["kappa"]["bytes"]["hin_Deva"] == pytest.approx(
        sum(len(e.split()) for e in ENG) / hin_bytes)

    report = write_report(run_dir)
    assert "Token parity" in report.read_text(encoding="utf-8")
    assert (run_dir / "figures" / "tokenizer_parity.png").stat().st_size > 0
    for f in run_dir.rglob("*"):
        if f.is_file() and f.suffix in {".json", ".jsonl", ".yaml", ".md", ".txt"}:
            content = f.read_text(encoding="utf-8")
            assert not any(s in content for s in ENG + HIN), f"text leaked into {f.name}"


def test_resume_refuses_to_mix_datasets(
    tmp_path: Path, byte_dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    _fake_igb_data(tmp_path / "data")
    cfg = _study(tmp_path, byte_dirs)
    common = ["--config", str(cfg), "--results-root", str(tmp_path / "results"),
              "--data-dir", str(tmp_path / "data")]
    run_dir = run_main(common + ["--tokenizers", "bytes"])
    meta_path = run_dir / "run.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["data_source"] = "flores_plus"  # pretend the first pass counted FLORES+ items
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="mix datasets"):
        run_main(common + ["--resume", str(run_dir)])
