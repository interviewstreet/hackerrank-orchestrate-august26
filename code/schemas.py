"""Typed contracts shared by the routing pipeline.

These dataclasses are the boundaries between modules. Raw CSV rows are converted
into these structures once, and later stages communicate through explicit
fields instead of loosely shaped dictionaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Input records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MessageRecord:
    """Normalized representation of an incoming or historical message row."""

    message_id: str
    user_id: str
    conversation_type: str
    group_id: str | None
    business_id: str | None
    sender_user_id: str | None
    created_at: datetime
    message_text: str
    media_type: str | None
    media_id: str | None
    forwarded_count: int


@dataclass(frozen=True)
class HistoricalRecord:
    """A historical message paired with the recipient reaction recorded for it."""

    message: MessageRecord
    event: dict[str, Any]


# ---------------------------------------------------------------------------
# Structured context: factual information surrounding the current message
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecipientContext:
    inside_dnd: bool
    do_not_disturb_window: str | None
    notifications_sent: int
    notifications_dismissed: int
    notification_fatigue: float
    messages_opened_30d: int
    messages_replied_30d: int
    notifications_dismissed_30d: int
    messages_reported_30d: int


@dataclass(frozen=True)
class GroupContext:
    group_id: str | None
    group_type: str | None
    user_role: str | None
    member_count: int
    messages_30d: int
    group_muted: bool
    messages_read_30d: int
    replies_sent_30d: int
    notifications_dismissed_30d: int


@dataclass(frozen=True)
class BusinessContext:
    business_id: str | None
    verified: bool
    domain_match: bool
    active_relationship: bool
    relationship_type: str | None
    allows_promotions: bool
    promotion_opt_out: bool
    reports_30d: int
    activity_count_180d: int
    messages_opened_30d: int
    messages_dismissed_30d: int
    messages_replied_30d: int


@dataclass(frozen=True)
class SenderContext:
    sender_user_id: str | None
    known_sender: bool
    previous_message_count: int


@dataclass(frozen=True)
class MessageContext:
    """All deterministic context available to routing for one message."""

    recipient: RecipientContext
    group: GroupContext
    business: BusinessContext
    sender: SenderContext

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Historical evidence retrieval
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvidenceCandidate:
    """One eligible historical message plus its transparent ranking features."""

    message_id: str
    created_at: str
    source_match: float
    text_similarity: float
    conversation_match: float
    reaction_signal: str
    reaction_strength: float
    recency_score: float
    relevance_score: float


@dataclass(frozen=True)
class EvidenceResult:
    """Ranked evidence and the bounded action support derived from it."""

    candidates: tuple[EvidenceCandidate, ...] = field(default_factory=tuple)
    selected_message_ids: tuple[str, ...] = field(default_factory=tuple)
    support_scores: dict[str, float] = field(default_factory=dict)
    dominant_action: str | None = None
    conflicting: bool = False


# ---------------------------------------------------------------------------
# Output and audit records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PredictionRow:
    """The exact logical row required by the challenge output contract."""

    message_id: str
    action: str
    message_type: str
    reason: str
    confidence: float
    evidence_message_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_csv_dict(self) -> dict[str, str]:
        evidence = ";".join(self.evidence_message_ids) if self.evidence_message_ids else "none"
        return {
            "message_id": self.message_id,
            "action": self.action,
            "message_type": self.message_type,
            "reason": self.reason,
            "confidence": f"{self.confidence:.2f}",
            "evidence_message_ids": evidence,
        }


@dataclass(frozen=True)
class DecisionTrace:
    """Auditable explanation of how a prediction was produced.

    The trace is deliberately richer than PredictionRow. It is a development
    artefact, not part of the final submission CSV.
    """

    message_id: str
    context: MessageContext
    message_type: str
    classification_factors: tuple[str, ...]
    action: str
    decisive_factors: tuple[str, ...]
    reason: str
    confidence: float
    policy_adjustments: tuple[str, ...] = field(default_factory=tuple)
    evidence_message_ids: tuple[str, ...] = field(default_factory=tuple)
    evidence_candidates: tuple[EvidenceCandidate, ...] = field(default_factory=tuple)
    evidence_support_scores: dict[str, float] = field(default_factory=dict)
    evidence_dominant_action: str | None = None
    evidence_conflicting: bool = False
    trace_version: str = "1.1"

    def to_prediction_row(self) -> PredictionRow:
        """Derive the final CSV row from the same source of truth as the trace."""

        return PredictionRow(
            message_id=self.message_id,
            action=self.action,
            message_type=self.message_type,
            reason=self.reason,
            confidence=self.confidence,
            evidence_message_ids=self.evidence_message_ids,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RoutingResult:
    """Return both submission output and inspectable reasoning from routing."""

    prediction: PredictionRow
    trace: DecisionTrace


@dataclass
class DatasetBundle:
    """Validated and indexed participant data loaded once for the batch run."""

    dataset_dir: Path
    messages: list[MessageRecord]
    sample_rows: list[dict[str, str]]
    users: dict[str, dict[str, str]]
    groups: dict[str, dict[str, str]]
    group_members: dict[tuple[str, str], dict[str, str]]
    businesses: dict[str, dict[str, str]]
    user_business_history: dict[tuple[str, str], dict[str, str]]
    historical_records: list[HistoricalRecord]
    history_by_id: dict[str, HistoricalRecord]
    images: dict[str, Path]
    voice_notes: dict[str, Path]
    daily_summaries: dict[str, list[dict[str, str]]]
