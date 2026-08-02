"""Retrieve the most relevant historical message_history.csv rows as
evidence for the current message, scoped to the same user/sender/business/
group. Uses TF-IDF + cosine similarity when scikit-learn is available and
there's enough text to build a vocabulary; falls back to the repetition
module's fuzzy matcher otherwise (e.g. very short texts, OCR/ASR noise).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from features.repetition import _similarity  # noqa: E402


def _tfidf_rank(query_text: str, candidates: List[dict]) -> List[Tuple[dict, float]]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        return []

    corpus_texts = [c.get("message_text", "") or "" for c in candidates]
    if not any(corpus_texts) or not query_text:
        return []

    documents = [query_text] + corpus_texts
    try:
        vectorizer = TfidfVectorizer(stop_words="english", min_df=1)
        matrix = vectorizer.fit_transform(documents)
    except ValueError:
        # e.g. empty vocabulary after stopword removal
        return []

    sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    ranked = sorted(zip(candidates, sims), key=lambda pair: pair[1], reverse=True)
    return [(c, float(s)) for c, s in ranked]


def _fuzzy_rank(query_text: str, candidates: List[dict]) -> List[Tuple[dict, float]]:
    scored = [(c, _similarity(query_text, c.get("message_text", "") or "")) for c in candidates]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


def find_evidence(
    query_text: str,
    candidates: List[dict],
    threshold: float = config.TFIDF_SIMILARITY_THRESHOLD,
    top_n: int = config.EVIDENCE_TOP_N,
) -> List[str]:
    """Return up to `top_n` message_history `message_id`s most similar to
    `query_text`, above `threshold`. Empty list ("none") if nothing qualifies.
    """
    if not query_text or not candidates:
        return []

    ranked = _tfidf_rank(query_text, candidates)
    if not ranked:
        ranked = _fuzzy_rank(query_text, candidates)

    ids = []
    for row, score in ranked[:top_n]:
        if score >= threshold and row.get("message_id"):
            ids.append(row["message_id"])
    return ids
