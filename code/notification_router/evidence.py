from __future__ import annotations

from dataclasses import dataclass

from notification_router.retrieval import Evidence


@dataclass(frozen=True)
class EvidenceSelection:
    message_ids: tuple[str, ...]
    support_kind: str
    recent: bool = False
    same_sender: bool = False
    mean_similarity: float = 0.0

    @property
    def serialized_ids(self) -> str:
        return (
            ";".join(self.message_ids)
            if self.message_ids
            else "none"
        )


def _selection(
    evidence: Evidence,
    message_ids: tuple[str, ...],
    support_kind: str,
) -> EvidenceSelection:
    selected = [
        item
        for item in evidence.items
        if item.message_id in message_ids
    ]
    return EvidenceSelection(
        message_ids=message_ids,
        support_kind=support_kind,
        recent=bool(selected) and all(
            item.age_days <= 30 for item in selected
        ),
        same_sender=bool(selected) and all(
            item.same_sender for item in selected
        ),
        mean_similarity=(
            round(
                sum(item.similarity for item in selected) / len(selected),
                3,
            )
            if selected
            else 0.0
        ),
    )


def select_supporting_evidence(
    evidence: Evidence,
    rule_id: str,
) -> EvidenceSelection:
    if rule_id in {"safety_gate", "ambiguity_safety_mute"}:
        if evidence.reported_message_ids:
            return _selection(
                evidence,
                evidence.reported_message_ids[:3],
                "reported",
            )
        return _selection(
            evidence,
            evidence.negative_message_ids[:3],
            "negative",
        )
    if rule_id in {"preference_mute", "default_mute"}:
        return _selection(
            evidence,
            evidence.negative_message_ids[:3],
            "negative",
        )
    if rule_id in {
        "urgency_notify",
        "preference_digest",
        "default_digest",
        "ambiguity_digest",
    }:
        return _selection(
            evidence,
            evidence.positive_message_ids[:3],
            "positive",
        )
    return EvidenceSelection((), "none")


def align_reason_with_evidence(
    reason: str,
    selection: EvidenceSelection,
) -> str:
    if not selection.message_ids:
        return reason
    suffix = {
        "reported": (
            " Similar earlier messages from this source were reported."
        ),
        "negative": (
            " Similar earlier messages were dismissed, muted, or reported."
        ),
        "positive": (
            " Similar earlier messages received positive engagement."
        ),
    }.get(selection.support_kind, "")
    return f"{reason}{suffix}"
