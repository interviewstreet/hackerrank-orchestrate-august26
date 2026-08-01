"""Validated domain and output models."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Action(StrEnum):
    NOTIFY = "notify"
    DIGEST = "digest"
    MUTE = "mute"


class MessageType(StrEnum):
    PERSONAL = "personal"
    URGENT = "urgent"
    EVENT = "event"
    PAYMENT = "payment"
    BUSINESS_UPDATE = "business_update"
    PROMOTION = "promotion"
    GREETING = "greeting"
    FORWARD = "forward"
    SPAM = "spam"
    SCAM = "scam"
    UNKNOWN = "unknown"


class OutputPrediction(BaseModel):
    """One validated row in the final output CSV."""

    model_config = ConfigDict(extra="forbid")

    message_id: str = Field(min_length=1)
    action: Action
    message_type: MessageType
    reason: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_message_ids: str

    @field_validator("evidence_message_ids")
    @classmethod
    def normalize_evidence(cls, value: str) -> str:
        normalized = value.strip()
        return normalized or "none"
