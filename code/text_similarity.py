"""Small, dependency-free text similarity helper for evidence retrieval.

This is intentionally a transparent local TF-IDF baseline rather than an
embedding service or vector database. It is deterministic, offline and easy to
inspect; a later slice may replace it behind the same retrieval interface.
"""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "been", "but", "by",
    "can", "could", "did", "do", "for", "from", "had", "has", "have", "he", "her",
    "here", "him", "his", "i", "if", "in", "is", "it", "its", "just", "me", "my",
    "no", "not", "of", "on", "or", "our", "please", "she", "so", "that", "the",
    "their", "them", "there", "they", "this", "to", "today", "was", "we", "were",
    "will", "with", "you", "your",
}


def tokenize(text: str) -> list[str]:
    """Normalize text into meaningful alphanumeric tokens."""

    return [
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if len(token) > 1 and token not in STOPWORDS
    ]


def tfidf_cosine_similarities(query: str, documents: list[str]) -> list[float]:
    """Compare one query with each document using local TF-IDF cosine scores."""

    if not documents:
        return []

    # The query and candidate documents form a tiny temporary corpus for this
    # incoming message. Rare shared words therefore contribute more than common
    # words, while cosine similarity avoids favouring longer messages.
    tokenized = [tokenize(query), *(tokenize(document) for document in documents)]
    if not tokenized[0]:
        return [0.0] * len(documents)

    document_count = len(tokenized)
    document_frequency: Counter[str] = Counter()
    for tokens in tokenized:
        document_frequency.update(set(tokens))

    def vector(tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        total = sum(counts.values()) or 1
        result: dict[str, float] = {}
        for token, count in counts.items():
            inverse_document_frequency = math.log((1 + document_count) / (1 + document_frequency[token])) + 1
            result[token] = (count / total) * inverse_document_frequency
        return result

    query_vector = vector(tokenized[0])
    query_norm = math.sqrt(sum(value * value for value in query_vector.values()))
    if query_norm == 0:
        return [0.0] * len(documents)

    similarities: list[float] = []
    for tokens in tokenized[1:]:
        document_vector = vector(tokens)
        document_norm = math.sqrt(sum(value * value for value in document_vector.values()))
        if document_norm == 0:
            similarities.append(0.0)
            continue
        dot_product = sum(
            value * document_vector.get(token, 0.0)
            for token, value in query_vector.items()
        )
        similarities.append(max(0.0, min(1.0, dot_product / (query_norm * document_norm))))
    return similarities
