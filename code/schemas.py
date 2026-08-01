from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MessageRecord:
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
    message: MessageRecord
    event: dict[str, Any]


@dataclass(frozen=True)
class PredictionRow:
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


@dataclass
class DatasetBundle:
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
