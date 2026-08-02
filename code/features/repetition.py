"""Near-duplicate detection of the current message's text against this
sender's/business's prior entries in message_history.csv. Prefers rapidfuzz
if installed (faster, better for short noisy text); falls back to stdlib
difflib so the pipeline never hard-depends on it.
"""
from __future__ import annotations

from difflib import SequenceMatcher
from typing import List, Tuple

try:
    from rapidfuzz import fuzz as _rf_fuzz

    _HAS_RAPIDFUZZ = True
except ImportError:
    _HAS_RAPIDFUZZ = False

DUPLICATE_THRESHOLD = 0.80  # 0..1 similarity considered "near-duplicate"


def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if _HAS_RAPIDFUZZ:
        return _rf_fuzz.token_sort_ratio(a, b) / 100.0
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def find_near_duplicates(
    message_text: str, candidate_history: List[dict], threshold: float = DUPLICATE_THRESHOLD
) -> List[Tuple[dict, float]]:
    """Return [(history_row, similarity)] for history rows whose text is a
    near-duplicate of `message_text`, sorted by similarity descending.
    """
    if not message_text:
        return []
    matches = []
    for row in candidate_history:
        hist_text = row.get("message_text", "")
        sim = _similarity(message_text, hist_text)
        if sim >= threshold:
            matches.append((row, sim))
    matches.sort(key=lambda pair: pair[1], reverse=True)
    return matches


def repetition_signal(message_text: str, candidate_history: List[dict]) -> dict:
    dupes = find_near_duplicates(message_text, candidate_history)
    return {
        "is_repeated": len(dupes) > 0,
        "repeat_count": len(dupes),
        "best_match": dupes[0][0] if dupes else None,
        "best_similarity": dupes[0][1] if dupes else 0.0,
    }
