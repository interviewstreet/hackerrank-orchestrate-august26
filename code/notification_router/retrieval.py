from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable

import pandas as pd

from notification_router.semantic import semantic_similarity


_MIN_TEXT_SIMILARITY = 0.12


@dataclass(frozen=True)
class EvidenceItem:
    message_id: str
    score: float
    similarity: float
    age_days: int
    reaction_strength: float
    reaction_polarity: str
    same_sender: bool


@dataclass(frozen=True)
class Evidence:
    message_ids: tuple[str, ...] = ()
    usefulness_adjustment: float = 0.0
    risk_adjustment: float = 0.0
    max_similarity: float = 0.0
    mean_similarity: float = 0.0
    reaction_strength: float = 0.0
    duplicate_count: int = 0
    negative_duplicate_count: int = 0
    positive_message_ids: tuple[str, ...] = ()
    negative_message_ids: tuple[str, ...] = ()
    reported_message_ids: tuple[str, ...] = ()
    items: tuple[EvidenceItem, ...] = ()

    @property
    def serialized_ids(self) -> str:
        return ";".join(self.message_ids) if self.message_ids else "none"

    @property
    def strength(self) -> float:
        return _clamp(
            self.max_similarity * 0.75 + self.reaction_strength * 0.25,
            0.0,
            1.0,
        )


def _present(value: Any) -> bool:
    return value is not None and not pd.isna(value) and str(value) != ""


def _same_source(message: Dict[str, Any], historical: pd.Series) -> bool:
    conversation_type = message.get("conversation_type")
    if conversation_type == "group":
        return _present(message.get("group_id")) and message.get("group_id") == historical.get("group_id")
    if conversation_type == "business":
        return _present(message.get("business_id")) and message.get("business_id") == historical.get("business_id")
    return _present(message.get("sender_user_id")) and message.get("sender_user_id") == historical.get("sender_user_id")


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _behavior_adjustments(events: Iterable[pd.Series]) -> tuple[float, float]:
    scores = []
    reported = False
    for event in events:
        score = (
            0.05 * float(event.get("message_opened", 0))
            + 0.20 * float(event.get("message_replied", 0))
            - 0.15 * float(event.get("notification_dismissed", 0))
            - 0.25 * float(event.get("muted_after_message", 0))
            - 0.35 * float(event.get("message_reported", 0))
        )
        scores.append(score)
        reported = reported or bool(event.get("message_reported", 0))

    usefulness = _clamp(sum(scores) / len(scores), -0.2, 0.2) if scores else 0.0
    risk = 0.35 if reported else 0.0
    return usefulness, risk


def _reaction_relevance(event: pd.Series | None) -> float:
    if event is None:
        return 0.0
    return min(
        1.0,
        0.10 * float(event.get("message_opened", 0))
        + 0.35 * float(event.get("message_replied", 0))
        + 0.20 * float(event.get("notification_dismissed", 0))
        + 0.45 * float(event.get("muted_after_message", 0))
        + 0.70 * float(event.get("message_reported", 0)),
    )


def _reaction_polarity(event: pd.Series | None) -> str:
    if event is None:
        return "none"
    if event.get("message_reported", 0):
        return "reported"
    if (
        event.get("notification_dismissed", 0)
        or event.get("muted_after_message", 0)
    ):
        return "negative"
    if event.get("message_opened", 0) or event.get("message_replied", 0):
        return "positive"
    return "none"


def retrieve_evidence(
    message: Dict[str, Any],
    message_history: pd.DataFrame,
    message_events: pd.DataFrame,
    limit: int = 3,
) -> Evidence:
    incoming_at = pd.to_datetime(message.get("created_at"), errors="coerce")
    user_id = message.get("user_id")
    if pd.isna(incoming_at) or not _present(user_id):
        return Evidence()

    history = message_history
    historical_times = pd.to_datetime(history["created_at"], errors="coerce")
    eligible = (
        (history["user_id"] == user_id)
        & historical_times.notna()
        & (historical_times < incoming_at)
    )
    candidates = history.loc[eligible].copy()
    candidates["_created_at"] = historical_times.loc[eligible]
    if candidates.empty:
        return Evidence()

    user_events = message_events[message_events["user_id"] == user_id]
    events_by_message = {
        str(event["message_id"]): event
        for _, event in user_events.iterrows()
    }
    ranked: list[
        tuple[float, float, float, int, bool, pd.Series]
    ] = []
    duplicate_count = 0
    negative_duplicate_count = 0
    raw_text = message.get("message_text")
    content_missing = (
        raw_text is None
        or pd.isna(raw_text)
        or not str(raw_text).strip()
    )
    has_media = message.get("media_type") in {"image", "voice"}
    for _, historical in candidates.iterrows():
        similarity = semantic_similarity(
            message.get("message_text"),
            historical.get("message_text"),
        )
        event = events_by_message.get(str(historical["message_id"]))
        if not content_missing and similarity.combined >= 0.72:
            duplicate_count += 1
            if event is not None and (
                event.get("notification_dismissed", 0)
                or event.get("muted_after_message", 0)
                or event.get("message_reported", 0)
            ):
                negative_duplicate_count += 1
        if not _same_source(message, historical):
            continue
        similarity_score = similarity.combined
        if similarity_score < _MIN_TEXT_SIMILARITY:
            if not (content_missing and has_media):
                continue
            similarity_score = _MIN_TEXT_SIMILARITY
        age_days = max((incoming_at - historical["_created_at"]).days, 0)
        recency = 1 / (1 + age_days / 30)
        reaction = _reaction_relevance(event)
        same_sender = (
            _present(message.get("sender_user_id"))
            and message.get("sender_user_id")
            == historical.get("sender_user_id")
        )
        score = (
            4.0
            + similarity_score * 3.0
            + recency * 2.0
            + reaction
            + (0.4 if same_sender else 0.0)
        )
        ranked.append(
            (
                score,
                similarity_score,
                reaction,
                age_days,
                same_sender,
                historical,
            )
        )

    ranked.sort(key=lambda item: (-item[0], str(item[5]["message_id"])))
    selected = ranked[:limit]
    if not selected:
        return Evidence(
            duplicate_count=duplicate_count,
            negative_duplicate_count=negative_duplicate_count,
        )

    message_ids = tuple(
        str(historical["message_id"])
        for _, _, _, _, _, historical in selected
    )
    matching_events = message_events[
        (message_events["user_id"] == user_id)
        & message_events["message_id"].isin(message_ids)
    ]
    usefulness, risk = _behavior_adjustments(
        event for _, event in matching_events.iterrows()
    )
    positive_ids = []
    negative_ids = []
    reported_ids = []
    for message_id in message_ids:
        event = events_by_message.get(message_id)
        if event is None:
            continue
        is_reported = bool(event.get("message_reported", 0))
        is_negative = bool(
            event.get("notification_dismissed", 0)
            or event.get("muted_after_message", 0)
            or is_reported
        )
        if is_reported:
            reported_ids.append(message_id)
        if is_negative:
            negative_ids.append(message_id)
        elif event.get("message_opened", 0) or event.get("message_replied", 0):
            positive_ids.append(message_id)
    return Evidence(
        message_ids=message_ids,
        usefulness_adjustment=usefulness,
        risk_adjustment=risk,
        max_similarity=max(item[1] for item in selected),
        mean_similarity=sum(item[1] for item in selected) / len(selected),
        reaction_strength=sum(item[2] for item in selected) / len(selected),
        duplicate_count=duplicate_count,
        negative_duplicate_count=negative_duplicate_count,
        positive_message_ids=tuple(positive_ids),
        negative_message_ids=tuple(negative_ids),
        reported_message_ids=tuple(reported_ids),
        items=tuple(
            EvidenceItem(
                message_id=str(historical["message_id"]),
                score=round(score, 4),
                similarity=round(similarity, 4),
                age_days=age_days,
                reaction_strength=round(reaction, 4),
                reaction_polarity=_reaction_polarity(
                    events_by_message.get(str(historical["message_id"]))
                ),
                same_sender=same_sender,
            )
            for (
                score,
                similarity,
                reaction,
                age_days,
                same_sender,
                historical,
            ) in selected
        ),
    )
