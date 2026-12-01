"""Parallel data loaders (ARCHITECTURE §8.1). Text lives only under git-ignored ``data/``.

Each loader returns ``ParallelItem``s keyed by item id with one text per language. Files are
downloaded once at a pinned dataset revision into ``data/<source>/<revision[:12]>/`` with
``huggingface_hub``; the token comes from the ``HF_TOKEN`` environment variable only.

Sources:
- ``flores_plus``: openlanguagedata/flores_plus (gated, CC BY-SA 4.0, no re-hosting). Files
  ``<split>/<lang>.jsonl`` with ``id``, ``text``, ``url``. Items are grouped into articles by
  ``url``.
- ``indicgenbench_flores_in``: google/IndicGenBench_flores_in (open, CC BY-SA 4.0). Files
  ``flores_en_<xx>_<split>.json`` with ``examples: [{source, target, ...}]``. No ids or article
  information. Each file shuffles the same English sentences differently, so languages are
  joined on the exact English sentence and the item id is the position in the en->hi file
  (the same set of unique English sentences in every file is checked).
- ``in22_gen``: gated; its file layout could not be inspected without a token, so the loader
  raises NotImplementedError instead of guessing.
"""

from __future__ import annotations

import json
import logging
import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

ENGLISH = "eng_Latn"


@dataclass(frozen=True)
class DataSource:
    repo_id: str
    revision: str
    gated: bool
    license: str


SOURCES: dict[str, DataSource] = {
    "flores_plus": DataSource(
        "openlanguagedata/flores_plus", "286d1e920e5ad8cf3a5bbbb5baac111d13d082de", True,
        "CC-BY-SA-4.0",
    ),
    "indicgenbench_flores_in": DataSource(
        "google/IndicGenBench_flores_in", "f8650438298df086750ff4973661bb58a201a5ee", False,
        "CC-BY-SA-4.0",
    ),
    "in22_gen": DataSource(
        "ai4bharat/IN22-Gen", "e042ab3d3063110b1a85efa0a59bdbf8553bb928", True, "CC-BY-4.0"
    ),
}

# IndicGenBench two-letter codes -> FLORES language codes
IGB_LANGS: dict[str, str] = {
    "hi": "hin_Deva", "bn": "ben_Beng", "ta": "tam_Taml", "te": "tel_Telu", "mr": "mar_Deva",
    "gu": "guj_Gujr", "kn": "kan_Knda", "ml": "mal_Mlym", "or": "ory_Orya", "pa": "pan_Guru",
    "ur": "urd_Arab", "as": "asm_Beng",
}


# Unicode normalisation applied to every text after loading (approved 2026-12-01): sources
# store the same letters composed or decomposed (e.g. IndicGenBench Bengali nukta letters), and
# SentencePiece tokenizers count the two forms differently. "none" keeps the raw text.
NORMALIZATIONS = ("NFC", "none")


class DataError(RuntimeError):
    """Dataset files are missing, inconsistent or not aligned across languages."""


class DataAccessError(DataError):
    """A gated dataset cannot be downloaded: no HF_TOKEN, or its terms are not accepted."""


@dataclass(frozen=True)
class ParallelItem:
    item_id: str
    doc_id: str | None  # article id when the source has one
    texts: dict[str, str]  # lang code -> text


# ----------------------------------------------------------------------------- parsers


def parse_flores_plus(files: dict[str, Path], split: str) -> list[ParallelItem]:
    rows = {lang: _read_jsonl(path) for lang, path in files.items()}
    ids = {lang: [r["id"] for r in rs] for lang, rs in rows.items()}
    first_lang = next(iter(ids))
    for lang, lang_ids in ids.items():
        if lang_ids != ids[first_lang]:
            raise DataError(f"FLORES+ ids of {lang} do not match {first_lang}")
    items = []
    for idx, ident in enumerate(ids[first_lang]):
        url = rows[ENGLISH][idx].get("url") if ENGLISH in rows else rows[first_lang][idx].get("url")
        texts = {lang: rs[idx]["text"] for lang, rs in rows.items()}
        items.append(ParallelItem(f"flores_plus:{split}:{ident}", url, texts))
    return items


def parse_indicgenbench(files: dict[str, Path], split: str) -> list[ParallelItem]:
    """``files`` maps IndicGenBench codes (hi, bn, ...) to their en->xx files; ``hi`` is required.

    Every file holds the same English sentences, but each in its own shuffled order. Items are
    therefore joined on the exact English sentence (never on position), and ordered as in the
    en->hi file, whose positions are the item ids. A file whose English set differs from the
    reference, or that repeats a sentence, is an error.
    """
    if "hi" not in files:
        raise DataError("the en->hi file is the reference order for IndicGenBench item ids")
    reference = _igb_pairs(files["hi"])
    english = [en for en, _ in reference]
    targets: dict[str, dict[str, str]] = {}
    for code, path in files.items():
        pairs = reference if code == "hi" else _igb_pairs(path)
        by_en = dict(pairs)
        if len(by_en) != len(pairs) or by_en.keys() != set(english):
            raise DataError(f"English sources in {Path(path).name} are not the same set of "
                            "unique sentences as in the en->hi file")
        targets[IGB_LANGS[code]] = by_en
    items = []
    for i, en in enumerate(english):
        texts = {ENGLISH: en, **{lang: t[en] for lang, t in targets.items()}}
        items.append(ParallelItem(f"indicgenbench_flores_in:{split}:{i}", None, texts))
    return items


def _igb_pairs(path: Path) -> list[tuple[str, str]]:
    examples = json.loads(Path(path).read_text(encoding="utf-8"))["examples"]
    return [(ex["source"], ex["target"]) for ex in examples]


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ----------------------------------------------------------------------------- loading


def load_parallel(
    source: str,
    split: str,
    langs: list[str],
    *,
    data_dir: str | Path = "data",
    download: bool = True,
    normalization: str = "NFC",
) -> list[ParallelItem]:
    """Items with texts for ``langs`` (English is always included, for EEW), Unicode-normalised
    with ``normalization`` (alignment checks run on the raw text first)."""
    if normalization not in NORMALIZATIONS:
        raise DataError(f"normalization must be one of {NORMALIZATIONS}, got {normalization!r}")
    items = _load_raw(source, split, langs, data_dir=data_dir, download=download)
    return normalize_items(items, normalization)


def normalize_items(items: list[ParallelItem], form: str) -> list[ParallelItem]:
    if form == "none":
        return items
    return [ParallelItem(it.item_id, it.doc_id,
                         {k: unicodedata.normalize(form, v) for k, v in it.texts.items()})
            for it in items]


def _load_raw(
    source: str, split: str, langs: list[str], *, data_dir: str | Path, download: bool
) -> list[ParallelItem]:
    if source == "in22_gen":
        raise NotImplementedError(
            "IN22-Gen loader not implemented: the dataset is gated and its file layout has not "
            "been inspected yet (needs HF_TOKEN with accepted terms)"
        )
    if source not in SOURCES:
        raise DataError(f"unknown source {source!r}; known: {sorted(SOURCES)}")
    src = SOURCES[source]
    local = Path(data_dir) / source / src.revision[:12]
    wanted = sorted(set(langs) | {ENGLISH})

    if source == "flores_plus":
        names = {lang: f"{split}/{lang}.jsonl" for lang in wanted}
        paths = {lang: _fetch(src, name, local, download) for lang, name in names.items()}
        return parse_flores_plus(paths, split)

    codes = [c for c, lang in IGB_LANGS.items() if lang in wanted]
    unknown = set(wanted) - {ENGLISH} - {IGB_LANGS[c] for c in codes}
    if unknown:
        raise DataError(f"IndicGenBench FLORES-IN has no {sorted(unknown)}")
    fetch = sorted(set(codes) | {"hi"})  # en->hi is always read: it fixes the item order
    paths = {c: _fetch(src, f"flores_en_{c}_{split}.json", local, download) for c in fetch}
    items = parse_indicgenbench(paths, split)
    keep = set(wanted)
    return [ParallelItem(i.item_id, i.doc_id, {k: v for k, v in i.texts.items() if k in keep})
            for i in items]


def _fetch(src: DataSource, filename: str, local: Path, download: bool) -> Path:
    path = local / filename
    if path.is_file():
        return path
    if not download:
        raise DataError(f"{path} not found and downloading is disabled")
    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN")
    if src.gated and not token:
        raise DataAccessError(
            f"{src.repo_id} is gated: accept its terms on Hugging Face and set HF_TOKEN"
        )
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    logger.info("downloading %s/%s@%s into %s", src.repo_id, filename, src.revision[:12], local)
    try:
        hf_hub_download(
            repo_id=src.repo_id, filename=filename, repo_type="dataset", revision=src.revision,
            local_dir=local, token=token,
        )
    except GatedRepoError as exc:
        raise DataAccessError(f"no access to {src.repo_id}: accept its terms") from exc
    except HfHubHTTPError as exc:
        status = getattr(exc.response, "status_code", None)
        if status in (401, 403):
            raise DataAccessError(f"no access to {src.repo_id} (HTTP {status})") from exc
        raise
    return path
