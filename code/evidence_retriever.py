"""Retrieve relevant, recipient-scoped historical messages.

Retrieval follows two stages:

1. enforce privacy and temporal eligibility rules; then
2. rank the remaining history by transparent relevance features.

Historical reactions are treated as noisy evidence about recipient preference,
not as ground-truth labels and not as authority over clear safety decisions.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from context_builder import parse_bool, parse_int
from schemas import DatasetBundle, EvidenceCandidate, EvidenceResult, HistoricalRecord, MessageRecord
from text_similarity import tfidf_cosine_similarities

# Retrieval is intentionally bounded: the output contract should contain only a
# few strong examples, while traces retain a few extra candidates for debugging.
MAX_SELECTED_EVIDENCE = 3
MAX_TRACE_CANDIDATES = 5
MIN_RELEVANCE_SCORE = 0.55
MIN_TEXT_SIMILARITY_WITHOUT_SOURCE = 0.22
RECENCY_HALF_LIFE_DAYS = 90.0


def _source_match(incoming: MessageRecord, historical: MessageRecord) -> float:
    """Score whether two messages came from the same business, group or sender."""

    if incoming.business_id and incoming.business_id == historical.business_id:
        return 1.0
    if incoming.group_id and incoming.group_id == historical.group_id:
        score = 0.8
        if incoming.sender_user_id and incoming.sender_user_id == historical.sender_user_id:
            score += 0.2
        return score
    if incoming.sender_user_id and incoming.sender_user_id == historical.sender_user_id:
        return 1.0
    return 0.0


def _reaction_signal(record: HistoricalRecord) -> tuple[str, float]:
    """Map observed behaviour to bounded notify/digest/mute support.

    These mappings are heuristics. For example, a dismissal may suggest lower
    value, but it does not prove that every similar future message should mute.
    """

    event = record.event
    opened = parse_bool(event.get("message_opened"))
    replied = parse_bool(event.get("message_replied"))
    dismissed = parse_bool(event.get("notification_dismissed"))
    muted = parse_bool(event.get("muted_after_message"))
    reported = parse_bool(event.get("message_reported"))
    reaction_minutes = parse_int(event.get("reaction_time_minutes"))

    if reported:
        return "mute_support", 1.0
    if dismissed and muted:
        return "mute_support", 0.95
    if dismissed:
        return "mute_support", 0.70
    if opened and replied and 0 < reaction_minutes <= 10:
        return "notify_support", 1.0
    if opened and replied:
        return "notify_support", 0.80
    if opened and not replied and reaction_minutes >= 60:
        return "digest_support", 0.85
    if opened and not replied:
        return "digest_support", 0.45
    return "neutral", 0.20


def _recency_score(incoming_at: datetime, historical_at: datetime) -> float:
    """Apply exponential time decay so recent equivalent evidence ranks higher."""

    age_days = max(0.0, (incoming_at - historical_at).total_seconds() / 86400.0)
    return 0.5 ** (age_days / RECENCY_HALF_LIFE_DAYS)


def _relevance_score(
    *,
    has_query_text: bool,
    source_match: float,
    text_similarity: float,
    conversation_match: float,
    reaction_strength: float,
    recency_score: float,
) -> float:
    """Combine inspectable ranking features into one bounded relevance score."""

    if has_query_text:
        # When content exists, semantic similarity is the strongest signal.
        score = (
            0.45 * text_similarity
            + 0.30 * source_match
            + 0.10 * conversation_match
            + 0.10 * reaction_strength
            + 0.05 * recency_score
        )
    else:
        # Blank media messages cannot be compared lexically yet, so same-source
        # history is weighted more heavily until multimodal normalization exists.
        score = (
            0.55 * source_match
            + 0.15 * conversation_match
            + 0.20 * reaction_strength
            + 0.10 * recency_score
        )
    return max(0.0, min(1.0, score))


def _eligible_history(bundle: DatasetBundle, incoming: MessageRecord) -> list[HistoricalRecord]:
    """Apply hard privacy and temporal boundaries before any ranking occurs."""

    return [
        record
        for record in bundle.historical_records
        if record.message.user_id == incoming.user_id
        and record.message.created_at < incoming.created_at
        and record.message.message_id != incoming.message_id
    ]


def retrieve_evidence(bundle: DatasetBundle, incoming: MessageRecord) -> EvidenceResult:
    """Return ranked candidates, selected IDs and bounded action support."""

    eligible = _eligible_history(bundle, incoming)
    if not eligible:
        return EvidenceResult(support_scores={"notify": 0.0, "digest": 0.0, "mute": 0.0})

    similarities = tfidf_cosine_similarities(
        incoming.message_text,
        [record.message.message_text for record in eligible],
    )
    candidates: list[EvidenceCandidate] = []
    has_query_text = bool(incoming.message_text.strip())

    # Keep every score component in the candidate so the ranking is auditable
    # from the JSONL trace rather than hidden inside a single opaque number.
    for record, text_similarity in zip(eligible, similarities, strict=True):
        source_match = _source_match(incoming, record.message)
        conversation_match = float(incoming.conversation_type == record.message.conversation_type)
        reaction_signal, reaction_strength = _reaction_signal(record)
        recency_score = _recency_score(incoming.created_at, record.message.created_at)
        relevance_score = _relevance_score(
            has_query_text=has_query_text,
            source_match=source_match,
            text_similarity=text_similarity,
            conversation_match=conversation_match,
            reaction_strength=reaction_strength,
            recency_score=recency_score,
        )
        candidates.append(
            EvidenceCandidate(
                message_id=record.message.message_id,
                created_at=record.message.created_at.isoformat(timespec="minutes"),
                source_match=round(source_match, 4),
                text_similarity=round(text_similarity, 4),
                conversation_match=round(conversation_match, 4),
                reaction_signal=reaction_signal,
                reaction_strength=round(reaction_strength, 4),
                recency_score=round(recency_score, 4),
                relevance_score=round(relevance_score, 4),
            )
        )

    candidates.sort(
        key=lambda candidate: (
            candidate.relevance_score,
            candidate.source_match,
            candidate.text_similarity,
            candidate.recency_score,
            candidate.message_id,
        ),
        reverse=True,
    )

    # Evidence is optional. Thresholds prevent unrelated history from being
    # emitted merely because every message must have a top-ranked candidate.
    selected: list[EvidenceCandidate] = []
    for candidate in candidates:
        if candidate.relevance_score < MIN_RELEVANCE_SCORE:
            continue
        if candidate.source_match == 0.0 and candidate.text_similarity < MIN_TEXT_SIMILARITY_WITHOUT_SOURCE:
            continue
        selected.append(candidate)
        if len(selected) == MAX_SELECTED_EVIDENCE:
            break

    # Convert selected reactions into action support. The router decides how
    # much authority this support receives; retrieval itself does not route.
    support_scores: defaultdict[str, float] = defaultdict(float)
    signal_to_action = {
        "notify_support": "notify",
        "digest_support": "digest",
        "mute_support": "mute",
    }
    for candidate in selected:
        action = signal_to_action.get(candidate.reaction_signal)
        if action:
            support_scores[action] += candidate.relevance_score * candidate.reaction_strength

    rounded_support = {
        action: round(support_scores.get(action, 0.0), 4)
        for action in ("notify", "digest", "mute")
    }
    ordered_support = sorted(rounded_support.items(), key=lambda item: item[1], reverse=True)
    dominant_action: str | None = None
    if ordered_support and ordered_support[0][1] >= 0.45:
        runner_up = ordered_support[1][1] if len(ordered_support) > 1 else 0.0
        if ordered_support[0][1] - runner_up >= 0.15:
            dominant_action = ordered_support[0][0]

    # Conflicting history should reduce certainty rather than force a majority.
    conflicting = sum(score >= 0.35 for score in rounded_support.values()) >= 2
    return EvidenceResult(
        candidates=tuple(candidates[:MAX_TRACE_CANDIDATES]),
        selected_message_ids=tuple(candidate.message_id for candidate in selected),
        support_scores=rounded_support,
        dominant_action=dominant_action,
        conflicting=conflicting,
    )
