"""Historical interaction and engagement features."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from notification_router.models import Action


@dataclass(frozen=True, slots=True)
class HistoricalOutcome:
    """Behavior-derived outcome for one historical notification."""

    message_id: str
    action: Action
    signal_strength: float


@dataclass(frozen=True, slots=True)
class BehaviorProfile:
    """Aggregated historical routing preference."""

    action: Action
    support: int
    total: int
    agreement: float
    evidence_message_ids: tuple[str, ...]


def infer_historical_outcome(
    message: Mapping[str, Any], event: Mapping[str, Any]
) -> HistoricalOutcome:
    """Map recorded user behavior to a deterministic routing outcome."""
    message_id = str(message["message_id"])
    if bool(event["message_reported"]) or bool(event["muted_after_message"]):
        return HistoricalOutcome(message_id, Action.MUTE, 1.0)
    if bool(event["notification_dismissed"]):
        return HistoricalOutcome(message_id, Action.MUTE, 0.95)
    if bool(event["message_replied"]):
        reaction_time = event["reaction_time_minutes"]
        strength = 0.98 if not pd.isna(reaction_time) and int(reaction_time) <= 10 else 0.9
        return HistoricalOutcome(message_id, Action.NOTIFY, strength)
    if bool(event["message_opened"]):
        return HistoricalOutcome(message_id, Action.DIGEST, 0.85)
    return HistoricalOutcome(message_id, Action.MUTE, 0.8)


def build_behavior_profile(
    pairs: Iterable[tuple[Mapping[str, Any], Mapping[str, Any]]],
    *,
    evidence_limit: int = 3,
) -> BehaviorProfile:
    """Aggregate behavior outcomes with stable tie-breaking and evidence selection."""
    outcomes = [infer_historical_outcome(message, event) for message, event in pairs]
    if not outcomes:
        return BehaviorProfile(
            Action.DIGEST,
            support=0,
            total=0,
            agreement=0.0,
            evidence_message_ids=(),
        )

    counts = Counter(outcome.action for outcome in outcomes)
    tie_order = (Action.DIGEST, Action.NOTIFY, Action.MUTE)
    action = max(tie_order, key=lambda candidate: (counts[candidate], -tie_order.index(candidate)))
    matching = [outcome for outcome in outcomes if outcome.action == action]
    return BehaviorProfile(
        action=action,
        support=len(matching),
        total=len(outcomes),
        agreement=len(matching) / len(outcomes),
        evidence_message_ids=tuple(
            outcome.message_id for outcome in matching[: max(0, evidence_limit)]
        ),
    )


def conversation_entity(message: Mapping[str, Any]) -> tuple[str, str]:
    """Return the conversation identity used by the behavior-only baseline."""
    conversation_type = str(message["conversation_type"])
    if conversation_type == "group":
        return conversation_type, str(message["group_id"])
    if conversation_type == "business":
        return conversation_type, str(message["business_id"])
    return conversation_type, str(message["sender_user_id"])
