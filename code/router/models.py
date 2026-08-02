"""Typed, standard-library-only domain and result contracts for the router.

This module defines the minimal validated data shapes shared across later
router phases (ingestion, classification, policy, output). It intentionally
implements nothing beyond construction-time validation:

- allowed routing actions and message types
- a `SubmissionRecord` matching the required `output.csv` row contract
- an `IncomingMessage` contract for rows read from `dataset/messages.csv`
- minimal dataclasses for validation findings, assembled message context,
  and internal (pre-output) assessments

No ingestion, classification, policy routing, output writing, or
provider/media evaluation logic lives here.
"""

from __future__ import annotations

import numbers
import re
from dataclasses import dataclass, field

ALLOWED_ACTIONS = frozenset({"notify", "digest", "mute"})

ALLOWED_MESSAGE_TYPES = frozenset(
    {
        "personal",
        "urgent",
        "event",
        "payment",
        "business_update",
        "promotion",
        "greeting",
        "forward",
        "spam",
        "scam",
        "unknown",
    }
)

# Incoming messages (dataset/messages.csv) use the fixed-width `msg_###`
# namespace: exactly three digits.
_INCOMING_MESSAGE_ID_RE = re.compile(r"^msg_\d{3}$")

# Historical evidence (dataset/message_history.csv) uses the fixed-width
# `message_####` namespace: exactly four digits. The two namespaces are
# disjoint by construction: an incoming id can never validate as evidence
# and vice versa.
_HISTORICAL_MESSAGE_ID_RE = re.compile(r"^message_\d{4}$")

_NO_EVIDENCE = "none"


class ValidationError(ValueError):
    """Raised when a router domain object is constructed with invalid data."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _validate_action(action: str) -> None:
    _require(
        action in ALLOWED_ACTIONS,
        f"action must be one of {sorted(ALLOWED_ACTIONS)}, got {action!r}",
    )


def _validate_message_type(message_type: str) -> None:
    _require(
        message_type in ALLOWED_MESSAGE_TYPES,
        f"message_type must be one of {sorted(ALLOWED_MESSAGE_TYPES)}, "
        f"got {message_type!r}",
    )


def _validate_confidence(confidence: float) -> None:
    _require(
        isinstance(confidence, numbers.Real) and not isinstance(confidence, bool),
        f"confidence must be numeric, got {confidence!r}",
    )
    _require(
        0 <= confidence <= 1,
        f"confidence must be within the inclusive range [0, 1], got {confidence!r}",
    )


def _validate_incoming_message_id(message_id: str) -> None:
    _require(
        isinstance(message_id, str) and bool(_INCOMING_MESSAGE_ID_RE.match(message_id)),
        "message_id must match the incoming 'msg_###' namespace and must not "
        f"be a historical evidence id, got {message_id!r}",
    )


def _validate_evidence_message_ids(evidence_message_ids: str) -> None:
    _require(
        isinstance(evidence_message_ids, str) and evidence_message_ids != "",
        "evidence_message_ids must be 'none' or one or more semicolon-"
        f"separated 'message_####' ids, got {evidence_message_ids!r}",
    )
    if evidence_message_ids == _NO_EVIDENCE:
        return
    ids = evidence_message_ids.split(";")
    for evidence_id in ids:
        _require(
            bool(_HISTORICAL_MESSAGE_ID_RE.match(evidence_id)),
            "each evidence id must match the historical 'message_####' "
            f"namespace and must not be an incoming message id, got {evidence_id!r} "
            f"within {evidence_message_ids!r}",
        )


@dataclass(frozen=True)
class SubmissionRecord:
    """One validated `output.csv` row: message_id,action,message_type,reason,
    confidence,evidence_message_ids."""

    message_id: str
    action: str
    message_type: str
    reason: str
    confidence: float
    evidence_message_ids: str

    def __post_init__(self) -> None:
        _validate_incoming_message_id(self.message_id)
        _validate_action(self.action)
        _validate_message_type(self.message_type)
        _validate_confidence(self.confidence)
        _validate_evidence_message_ids(self.evidence_message_ids)


@dataclass(frozen=True)
class IncomingMessage:
    """A validated incoming message contract (one row of
    `dataset/messages.csv`), scoped to the `msg_###` id namespace."""

    message_id: str
    message_text: str

    def __post_init__(self) -> None:
        _validate_incoming_message_id(self.message_id)


@dataclass(frozen=True)
class ValidationFinding:
    """A single validation finding: which field, and what went wrong."""

    field: str
    message: str


@dataclass(frozen=True)
class MessageContext:
    """Assembled context for one incoming message ahead of assessment."""

    message_id: str
    message_text: str
    sender_id: str
    evidence_message_ids: str = _NO_EVIDENCE


@dataclass(frozen=True)
class InternalAssessment:
    """An internal, pre-output-row assessment of a message."""

    action: str
    message_type: str
    confidence: float
    rationale: str
    evidence_message_ids: str = _NO_EVIDENCE
