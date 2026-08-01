"""Normalized lexical, semantic, urgency, and risk features."""

from __future__ import annotations

import re
import unicodedata

WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_text(value: object) -> str:
    """Normalize text without erasing domains, mentions, numbers, or Hinglish tokens."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return WHITESPACE_PATTERN.sub(" ", text).strip()
