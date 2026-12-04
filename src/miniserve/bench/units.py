"""Content units (ARCHITECTURE §8.2).

EEW (English-equivalent words) of an aligned item = whitespace-separated words of its English
version. The content is identical across languages, so any cost divided by EEW is comparable.
Native words and characters are recorded too, for transparency.
"""

from __future__ import annotations


def eew(english_text: str) -> int:
    return len(english_text.split())


def content_counts(text: str) -> dict[str, int]:
    """Native whitespace words and Unicode characters of a text in any language."""
    return {"native_words": len(text.split()), "chars": len(text)}
