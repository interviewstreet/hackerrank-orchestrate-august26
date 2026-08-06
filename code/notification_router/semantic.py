from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd


_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "at",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "with",
    "you",
    "your",
}

_CONCEPT_TERMS = {
    "account_security": (
        "account verification",
        "verify account",
        "login code",
        "otp",
        "one time password",
        "password",
        "account access",
        "account blocked",
        "profile blocked",
    ),
    "delivery": (
        "shipment",
        "shipping",
        "delivery",
        "package",
        "parcel",
        "tracking",
        "order dispatch",
    ),
    "school_notice": (
        "school update",
        "school circular",
        "circular",
        "consent form",
        "bus timing",
        "parent notice",
        "teacher update",
    ),
    "payment": (
        "payment",
        "invoice",
        "bank transfer",
        "card payment",
        "wallet",
        "fee",
    ),
    "schedule_change": (
        "time change",
        "timing change",
        "rescheduled",
        "schedule update",
        "meeting moved",
        "leaving early",
    ),
    "promotion": (
        "offer",
        "sale",
        "discount",
        "promo code",
        "limited time",
        "exclusive savings",
    ),
}


@dataclass(frozen=True)
class SimilarityBreakdown:
    concept: float
    token: float
    character: float
    combined: float
    shared_concepts: tuple[str, ...]


def _normalize(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in text.split()
        if len(token) > 2 and token not in _STOP_WORDS
    }


def _character_ngrams(text: str, size: int = 3) -> set[str]:
    compact = text.replace(" ", "")
    if len(compact) < size:
        return {compact} if compact else set()
    return {
        compact[index : index + size]
        for index in range(len(compact) - size + 1)
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def extract_concepts(value: Any) -> set[str]:
    text = _normalize(value)
    return {
        concept
        for concept, phrases in _CONCEPT_TERMS.items()
        if any(phrase in text for phrase in phrases)
    }


def semantic_similarity(left: Any, right: Any) -> SimilarityBreakdown:
    left_text = _normalize(left)
    right_text = _normalize(right)
    left_concepts = extract_concepts(left_text)
    right_concepts = extract_concepts(right_text)
    concept_score = _jaccard(left_concepts, right_concepts)
    token_score = _jaccard(_tokens(left_text), _tokens(right_text))
    character_score = _jaccard(
        _character_ngrams(left_text),
        _character_ngrams(right_text),
    )

    if left_concepts and right_concepts:
        combined = (
            concept_score * 0.5
            + token_score * 0.3
            + character_score * 0.2
        )
    else:
        combined = token_score * 0.6 + character_score * 0.4

    return SimilarityBreakdown(
        concept=round(concept_score, 4),
        token=round(token_score, 4),
        character=round(character_score, 4),
        combined=round(combined, 4),
        shared_concepts=tuple(sorted(left_concepts & right_concepts)),
    )
