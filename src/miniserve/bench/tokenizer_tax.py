"""Token-level tax (P5, ROADMAP 2A, ARCHITECTURE §8.1-8.5), CPU only.

For every tokenizer x language x aligned item: the number of tokens (no special tokens), the
item's EEW (English words of the same item), native words and characters. From those:

- parity ``rho_L``: median over items of ``tok_L(i) / tok_en(i)`` (same tokenizer, same item),
  with the mean and paired bootstrap 95% CIs (items resampled); ``rho_sum`` is the
  corpus-level ratio of total tokens (the definition used by Johny et al. 2026), for comparison;
- tokens per EEW and its inverse **kappa = EEW per token**, both as a ratio of sums over items
  (approved definition: total EEW / total tokens), with bootstrap CIs; the median of per-item
  EEW/token is recorded alongside for transparency, not used by CF-VTC;
- characters and native words per item.

Outputs in the run folder: ``tokens.jsonl`` (ids and counts only, schema-checked),
``summary.json`` and ``kappa.yaml``; with ``kappa_out`` set, kappa is also written there for
CF-VTC, with the run id it came from.

Token counting is deterministic, so there is one pass (no repeats); the CIs come from
resampling items. Runs resume per (tokenizer, language) unit, so tokenizers that become
available later (gated access approved) are added to the same run with ``--resume``.
"""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median
from typing import Any, Literal

import yaml

from miniserve.bench import metrics as m
from miniserve.bench.data import ENGLISH, SOURCES, DataAccessError, ParallelItem, load_parallel
from miniserve.bench.schema import TokenWriter, validate_summary
from miniserve.bench.units import content_counts, eew
from miniserve.config import ConfigError, load_yaml
from miniserve.utils.runs import Run, read_jsonl

logger = logging.getLogger(__name__)

# Files AutoTokenizer may need; weights are never downloaded.
TOKENIZER_FILES = ["tokenizer*", "special_tokens_map.json", "*.model", "config.json",
                   "vocab*", "merges.txt", "added_tokens.json"]
KAPPA_DEFINITION = "EEW per token = total English words / total tokens over all items"

Count = Callable[[str], int]


def _require(ok: bool, where: str, message: str) -> None:
    if not ok:
        raise ConfigError(f"{where}: {message}")


# ----------------------------------------------------------------------------- config


@dataclass
class TokenizerSpec:
    kind: Literal["hf", "tiktoken"]
    id: str
    revision: str | None = None
    gated: bool = False

    def validate(self, prefix: str = "") -> None:
        local = Path(self.id).is_dir()
        _require(self.kind != "hf" or local or bool(self.revision), f"{prefix}revision",
                 "a Hub tokenizer needs a pinned revision")
        _require(self.kind != "tiktoken" or self.revision is None, f"{prefix}revision",
                 "tiktoken encodings have no revision")


@dataclass
class TokenizerRegistry:
    tokenizers: dict[str, TokenizerSpec]

    def validate(self, prefix: str = "") -> None:
        _require(bool(self.tokenizers), f"{prefix}tokenizers", "must not be empty")


@dataclass
class TokenizerStudyConfig:
    name: str
    study: Literal["tokenizer_tax"]
    tokenizers: list[str]
    langs: list[str]
    source: str = "flores_plus"
    split: str = "devtest"
    fallback_source: str | None = None
    fallback_split: str = "test"
    registry: str = "configs/tokenizers.yaml"
    kappa_out: str | None = None
    n_boot: int = 2000
    seed: int = 0
    max_items: int | None = None  # for tests and quick looks; None = every item
    normalization: Literal["NFC", "none"] = "NFC"  # Unicode form applied before tokenizing

    def validate(self, prefix: str = "") -> None:
        _require(bool(self.name), f"{prefix}name", "must not be empty")
        _require(bool(self.tokenizers), f"{prefix}tokenizers", "must not be empty")
        _require(len(set(self.tokenizers)) == len(self.tokenizers), f"{prefix}tokenizers",
                 "duplicates")
        _require(ENGLISH in self.langs, f"{prefix}langs", f"must include {ENGLISH}")
        _require(self.source in SOURCES, f"{prefix}source", f"expected one of {sorted(SOURCES)}")
        _require(self.fallback_source is None or self.fallback_source in SOURCES,
                 f"{prefix}fallback_source", f"expected one of {sorted(SOURCES)}")
        _require(self.n_boot >= 100, f"{prefix}n_boot", "must be >= 100")
        _require(self.max_items is None or self.max_items >= 1, f"{prefix}max_items", ">= 1")


# ----------------------------------------------------------------------------- tokenizers


class TokenizerAccessError(RuntimeError):
    """A gated tokenizer cannot be downloaded (no HF_TOKEN, or terms not accepted)."""


def load_counter(spec: TokenizerSpec) -> tuple[Count, dict[str, Any]]:
    """A function text -> number of tokens (no special tokens), and facts for run.json."""
    if spec.kind == "tiktoken":
        import tiktoken

        enc = tiktoken.get_encoding(spec.id)
        info = {"kind": "tiktoken", "id": spec.id, "vocab_size": enc.n_vocab,
                "tiktoken_version": tiktoken.__version__}
        return (lambda text: len(enc.encode_ordinary(text))), info

    from transformers import AutoTokenizer

    path = Path(spec.id) if Path(spec.id).is_dir() else _download_tokenizer(spec)
    tok = AutoTokenizer.from_pretrained(path)
    info = {"kind": "hf", "id": spec.id, "revision": spec.revision,
            "class": type(tok).__name__, "vocab_size": len(tok)}
    return (lambda text: len(tok(text, add_special_tokens=False)["input_ids"])), info


def _download_tokenizer(spec: TokenizerSpec) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    token = os.environ.get("HF_TOKEN")
    hint = f"accept the terms at https://huggingface.co/{spec.id} and set HF_TOKEN"
    if spec.gated and not token:
        raise TokenizerAccessError(f"{spec.id} is gated: {hint}")
    try:
        return Path(snapshot_download(spec.id, revision=spec.revision,
                                      allow_patterns=TOKENIZER_FILES, token=token))
    except GatedRepoError as exc:
        raise TokenizerAccessError(f"no access to {spec.id}: {hint}") from exc
    except HfHubHTTPError as exc:
        if getattr(exc.response, "status_code", None) in (401, 403):
            raise TokenizerAccessError(f"no access to {spec.id}: {hint}") from exc
        raise


# ----------------------------------------------------------------------------- data


@dataclass
class StudyData:
    items: list[ParallelItem]
    source: str
    split: str
    fallback_reason: str | None = None
    counts: dict[tuple[str, str], dict[str, int]] = field(default_factory=dict)

    def content(self, lang: str, item: ParallelItem) -> dict[str, int]:
        return self.counts[(lang, item.item_id)]


def load_study_data(cfg: TokenizerStudyConfig, *, data_dir: str | Path,
                    download: bool) -> StudyData:
    """FLORES+ (or the configured source); on an *access* error only, the fallback source."""
    try:
        items = load_parallel(cfg.source, cfg.split, cfg.langs, data_dir=data_dir,
                              download=download, normalization=cfg.normalization)
        data = StudyData(items, cfg.source, cfg.split)
    except DataAccessError as exc:
        if cfg.fallback_source is None:
            raise
        logger.warning("%s; using fallback %s/%s", exc, cfg.fallback_source, cfg.fallback_split)
        items = load_parallel(cfg.fallback_source, cfg.fallback_split, cfg.langs,
                              data_dir=data_dir, download=download,
                              normalization=cfg.normalization)
        data = StudyData(items, cfg.fallback_source, cfg.fallback_split, str(exc))
    if cfg.max_items is not None:
        data.items = data.items[: cfg.max_items]
    for it in data.items:
        words = eew(it.texts[ENGLISH])
        for lang in cfg.langs:
            c = content_counts(it.texts[lang])
            data.counts[(lang, it.item_id)] = {"eew": words, **c}
    return data


# ----------------------------------------------------------------------------- counting


def count_tokens(
    run: Run, data: StudyData, tokenizers: dict[str, Count], langs: Sequence[str]
) -> int:
    """Append tokens.jsonl rows for every (tokenizer, language) unit not complete yet."""
    path = run.path / "tokens.jsonl"
    done = _complete_units(read_jsonl(path), len(data.items))
    written = 0
    with TokenWriter(path) as out:
        for name, count in tokenizers.items():
            for lang in langs:
                if (name, lang) in done:
                    continue
                for it in data.items:
                    c = data.content(lang, it)
                    out.write({"tokenizer": name, "lang": lang, "item_id": it.item_id,
                               "n_tokens": count(it.texts[lang]), "eew": c["eew"],
                               "native_words": c["native_words"], "chars": c["chars"]})
                    written += 1
                logger.info("%s %s: %d items", name, lang, len(data.items))
    return written


def _complete_units(rows: list[dict[str, Any]], n_items: int) -> set[tuple[str, str]]:
    items: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in rows:
        items[(r["tokenizer"], r["lang"])].add(r["item_id"])
    return {unit for unit, ids in items.items() if len(ids) >= n_items}


# ----------------------------------------------------------------------------- summary


def _dedupe(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, dict[str, Any]]]:
    """(tokenizer, lang) -> item_id -> row. A unit interrupted and redone has duplicate rows;
    token counts are deterministic, so duplicates must agree."""
    out: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        unit = out[(r["tokenizer"], r["lang"])]
        prev = unit.get(r["item_id"])
        if prev is not None and prev["n_tokens"] != r["n_tokens"]:
            raise ValueError(f"{r['tokenizer']} {r['lang']} {r['item_id']}: token counts differ "
                             f"between duplicate rows ({prev['n_tokens']} vs {r['n_tokens']})")
        unit[r["item_id"]] = r
    return out


def _cell(ci: m.CI, n: int, key: str = "median") -> dict[str, float]:
    est, lo, hi = ci
    return {key: est, "ci_lo": lo, "ci_hi": hi, "n": n}


def summarize_tokens(rows: list[dict[str, Any]], *, n_boot: int = 2000,
                     seed: int = 0) -> dict[str, Any]:
    """summary["tokenizer_tax"][tokenizer][lang] = parity, tokens/EEW, kappa, content counts."""
    units = _dedupe(rows)
    block: dict[str, Any] = {}
    for (name, lang), by_item in sorted(units.items()):
        english = units.get((name, ENGLISH))
        if english is None:
            raise ValueError(f"{name}: no {ENGLISH} rows; parity needs English")
        tok = {i: float(r["n_tokens"]) for i, r in by_item.items()}
        tok_en = {i: float(r["n_tokens"]) for i, r in english.items()}
        words = {i: float(r["eew"]) for i, r in by_item.items()}
        if any(v == 0 for v in tok_en.values()):
            raise ValueError(f"{name}: an English item has 0 tokens; parity is undefined")
        n = len(set(tok) & set(tok_en))
        boot = {"n_boot": n_boot, "seed": seed}
        per_item_kappa = [words[i] / tok[i] for i in tok if tok[i] > 0]
        block.setdefault(name, {})[lang] = {
            "rho": _cell(m.paired_ratio(tok, tok_en, median, **boot), n),
            "rho_mean": _cell(m.paired_ratio(tok, tok_en, mean, **boot), n, "mean"),
            # corpus-level parity (total tokens in L / in English), as in Johny et al. 2026
            "rho_sum": _cell(m.ratio_of_sums(tok, tok_en, **boot), n, "value"),
            "tokens_per_eew": _cell(m.ratio_of_sums(tok, words, **boot), len(tok), "value"),
            "kappa": _cell(m.ratio_of_sums(words, tok, **boot), len(tok), "value"),
            "kappa_item_median": _cell(m.bootstrap_ci(per_item_kappa, median, **boot),
                                       len(per_item_kappa)),
            "tokens_per_item": _cell(m.bootstrap_ci(list(tok.values()), median, **boot),
                                     len(tok)),
            "chars_per_item": _cell(m.bootstrap_ci(
                [float(r["chars"]) for r in by_item.values()], median, **boot), len(by_item)),
            "native_words_per_item": _cell(m.bootstrap_ci(
                [float(r["native_words"]) for r in by_item.values()], median, **boot),
                len(by_item)),
        }
    return {"tokenizer_tax": block}


def kappa_table(summary: dict[str, Any], *, run_dir: Path, meta: dict[str, Any]) -> dict:
    """The calibration file CF-VTC reads: kappa per (tokenizer, language) and where it came
    from. Values are copied from summary.json, never recomputed or rounded."""
    block = summary["tokenizer_tax"]
    return {
        "source_run": f"{meta['experiment']}/{meta['run_id']}",
        "source_path": run_dir.as_posix(),
        "definition": KAPPA_DEFINITION,
        "data": {k: meta.get(k) for k in ("data_source", "data_split", "data_revision",
                                          "data_normalization")},
        "tokenizers": {name: meta.get("tokenizers", {}).get(name) for name in block},
        "tokenizers_pending": meta.get("tokenizers_pending", []),
        "kappa": {name: {lang: v["kappa"]["value"] for lang, v in sorted(langs.items())}
                  for name, langs in sorted(block.items())},
    }


def write_outputs(run: Run, cfg: TokenizerStudyConfig) -> dict[str, Any]:
    import json

    summary = summarize_tokens(read_jsonl(run.path / "tokens.jsonl"), n_boot=cfg.n_boot,
                               seed=cfg.seed)
    validate_summary(summary)
    (run.path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                           encoding="utf-8")
    table = kappa_table(summary, run_dir=run.path, meta=run.read_meta())
    header = "# Generated by miniserve.bench.tokenizer_tax from the run named below; do not edit.\n"
    text = header + yaml.safe_dump(table, sort_keys=False, allow_unicode=True)
    (run.path / "kappa.yaml").write_text(text, encoding="utf-8")
    if cfg.kappa_out:
        Path(cfg.kappa_out).parent.mkdir(parents=True, exist_ok=True)
        Path(cfg.kappa_out).write_text(text, encoding="utf-8")
        logger.info("wrote %s", cfg.kappa_out)
    return summary


# ----------------------------------------------------------------------------- run


def run_tokenizer_study(cfg: TokenizerStudyConfig, run: Run, *, data_dir: str | Path,
                        download: bool, only: Sequence[str] | None = None) -> dict[str, Any]:
    registry = load_yaml(cfg.registry, TokenizerRegistry).tokenizers
    selected = list(only) if only else list(cfg.tokenizers)
    unknown = [t for t in selected if t not in registry or t not in cfg.tokenizers]
    if unknown:
        raise ConfigError(f"tokenizers {unknown} are not in the config and registry")

    data = load_study_data(cfg, data_dir=data_dir, download=download)
    counters, infos = {}, {}
    for name in selected:
        counters[name], infos[name] = load_counter(registry[name])
    meta = run.read_meta()
    if meta.get("data_normalization") not in (None, cfg.normalization):
        raise ValueError(f"this run used {meta['data_normalization']} text; resuming it with "
                         f"{cfg.normalization} would mix normalisations. Start a new run.")
    if meta.get("data_source") not in (None, data.source):
        raise ValueError(f"this run counted {meta['data_source']} items; resuming it with "
                         f"{data.source} would mix datasets. Start a new run instead.")
    done_before = meta.get("tokenizers", {})
    src = SOURCES[data.source]
    run.update_meta(
        study="tokenizer_tax",
        data_source=data.source,
        data_repo=src.repo_id,
        data_revision=src.revision,
        data_split=data.split,
        data_requested=f"{cfg.source}/{cfg.split}",
        data_fallback_reason=data.fallback_reason,
        data_normalization=cfg.normalization,
        n_items=len(data.items),
        langs=list(cfg.langs),
        tokenizers={**done_before, **infos},
        tokenizers_pending=[t for t in cfg.tokenizers if t not in {**done_before, **infos}],
    )
    count_tokens(run, data, counters, cfg.langs)
    return write_outputs(run, cfg)
