"""Behavior-based tests for the router's typed domain/result contracts.

These tests exercise `code/router/models.py` only through its public,
documented behavior: allowed-value validation, confidence bounds, and the
two distinct ID namespaces (`msg_###` incoming vs `message_####` historical
evidence). No implementation internals are asserted.
"""

import pytest

from router.models import (
    ALLOWED_ACTIONS,
    ALLOWED_MESSAGE_TYPES,
    IncomingMessage,
    InternalAssessment,
    MessageContext,
    SubmissionRecord,
    ValidationError,
    ValidationFinding,
)


# ---------------------------------------------------------------------------
# Allowed action / message type validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("action", sorted(ALLOWED_ACTIONS))
def test_submission_record_accepts_each_allowed_action(action):
    record = SubmissionRecord(
        message_id="msg_001",
        action=action,
        message_type="personal",
        reason="looks routine",
        confidence=0.5,
        evidence_message_ids="none",
    )
    assert record.action == action


def test_submission_record_rejects_invalid_action():
    with pytest.raises(ValidationError):
        SubmissionRecord(
            message_id="msg_001",
            action="snooze",
            message_type="personal",
            reason="not a real action",
            confidence=0.5,
            evidence_message_ids="none",
        )


@pytest.mark.parametrize("message_type", sorted(ALLOWED_MESSAGE_TYPES))
def test_submission_record_accepts_each_allowed_message_type(message_type):
    record = SubmissionRecord(
        message_id="msg_002",
        action="notify",
        message_type=message_type,
        reason="covers each type",
        confidence=1.0,
        evidence_message_ids="none",
    )
    assert record.message_type == message_type


def test_submission_record_rejects_invalid_message_type():
    with pytest.raises(ValidationError):
        SubmissionRecord(
            message_id="msg_002",
            action="notify",
            message_type="not_a_real_type",
            reason="bad type",
            confidence=0.5,
            evidence_message_ids="none",
        )


def test_allowed_message_types_are_exactly_the_specified_set():
    assert ALLOWED_MESSAGE_TYPES == {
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


def test_allowed_actions_are_exactly_the_specified_set():
    assert ALLOWED_ACTIONS == {"notify", "digest", "mute"}


# ---------------------------------------------------------------------------
# Confidence bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("confidence", [0, 0.0, 1, 1.0, 0.42])
def test_submission_record_accepts_confidence_within_inclusive_bounds(confidence):
    record = SubmissionRecord(
        message_id="msg_003",
        action="mute",
        message_type="spam",
        reason="within bounds",
        confidence=confidence,
        evidence_message_ids="none",
    )
    assert record.confidence == confidence


@pytest.mark.parametrize("confidence", [-0.0001, -1, 1.0001, 2])
def test_submission_record_rejects_confidence_outside_bounds(confidence):
    with pytest.raises(ValidationError):
        SubmissionRecord(
            message_id="msg_003",
            action="mute",
            message_type="spam",
            reason="out of bounds",
            confidence=confidence,
            evidence_message_ids="none",
        )


@pytest.mark.parametrize("confidence", [True, False])
def test_submission_record_rejects_boolean_confidence(confidence):
    """bool is a numbers.Real subtype in Python but must not be accepted as
    a confidence value."""
    with pytest.raises(ValidationError):
        SubmissionRecord(
            message_id="msg_003",
            action="mute",
            message_type="spam",
            reason="boolean is not a valid confidence",
            confidence=confidence,
            evidence_message_ids="none",
        )


# ---------------------------------------------------------------------------
# Evidence ID namespace (message_####) vs incoming ID namespace (msg_###)
# ---------------------------------------------------------------------------


def test_submission_record_accepts_none_as_evidence():
    record = SubmissionRecord(
        message_id="msg_004",
        action="digest",
        message_type="event",
        reason="no useful history",
        confidence=0.3,
        evidence_message_ids="none",
    )
    assert record.evidence_message_ids == "none"


def test_submission_record_accepts_single_historical_evidence_id():
    record = SubmissionRecord(
        message_id="msg_004",
        action="digest",
        message_type="event",
        reason="one prior message",
        confidence=0.3,
        evidence_message_ids="message_0107",
    )
    assert record.evidence_message_ids == "message_0107"


def test_submission_record_accepts_multiple_semicolon_separated_evidence_ids():
    record = SubmissionRecord(
        message_id="msg_004",
        action="digest",
        message_type="event",
        reason="several prior messages",
        confidence=0.3,
        evidence_message_ids="message_0029;message_0231;message_0080",
    )
    assert record.evidence_message_ids == "message_0029;message_0231;message_0080"


def test_submission_record_rejects_incoming_style_id_as_evidence():
    """An incoming msg_### id must not be usable as historical evidence."""
    with pytest.raises(ValidationError):
        SubmissionRecord(
            message_id="msg_004",
            action="digest",
            message_type="event",
            reason="wrong namespace used for evidence",
            confidence=0.3,
            evidence_message_ids="msg_023",
        )


def test_submission_record_rejects_malformed_evidence_id():
    with pytest.raises(ValidationError):
        SubmissionRecord(
            message_id="msg_004",
            action="digest",
            message_type="event",
            reason="garbage evidence",
            confidence=0.3,
            evidence_message_ids="not_an_id",
        )


def test_submission_record_rejects_empty_evidence_string():
    with pytest.raises(ValidationError):
        SubmissionRecord(
            message_id="msg_004",
            action="digest",
            message_type="event",
            reason="empty evidence",
            confidence=0.3,
            evidence_message_ids="",
        )


def test_submission_record_rejects_evidence_list_with_one_bad_entry():
    with pytest.raises(ValidationError):
        SubmissionRecord(
            message_id="msg_004",
            action="digest",
            message_type="event",
            reason="mixed valid/invalid evidence",
            confidence=0.3,
            evidence_message_ids="message_0029;msg_023",
        )


# ---------------------------------------------------------------------------
# Incoming message ID namespace
# ---------------------------------------------------------------------------


def test_incoming_message_accepts_msg_style_id():
    incoming = IncomingMessage(message_id="msg_023", message_text="hello")
    assert incoming.message_id == "msg_023"


def test_incoming_message_rejects_historical_style_id():
    """A historical message_#### id must not be usable as an incoming ID."""
    with pytest.raises(ValidationError):
        IncomingMessage(message_id="message_0107", message_text="hello")


def test_incoming_message_rejects_malformed_id():
    with pytest.raises(ValidationError):
        IncomingMessage(message_id="not_an_id", message_text="hello")


@pytest.mark.parametrize("message_id", ["msg_1", "msg_0001", "msg_99999"])
def test_incoming_message_rejects_wrong_width_id(message_id):
    """Incoming ids must be exactly three digits: msg_### (not fewer/more)."""
    with pytest.raises(ValidationError):
        IncomingMessage(message_id=message_id, message_text="hello")


@pytest.mark.parametrize("evidence_message_ids", ["message_1", "message_99999"])
def test_submission_record_rejects_wrong_width_evidence_id(evidence_message_ids):
    """Historical evidence ids must be exactly four digits: message_#### (not fewer/more)."""
    with pytest.raises(ValidationError):
        SubmissionRecord(
            message_id="msg_004",
            action="digest",
            message_type="event",
            reason="wrong width evidence id",
            confidence=0.3,
            evidence_message_ids=evidence_message_ids,
        )


# ---------------------------------------------------------------------------
# Minimal supporting dataclasses can be constructed explicitly
# ---------------------------------------------------------------------------


def test_validation_finding_can_be_constructed_with_explicit_values():
    finding = ValidationFinding(field="confidence", message="out of range")
    assert finding.field == "confidence"
    assert finding.message == "out of range"


def test_message_context_can_be_constructed_with_explicit_values():
    context = MessageContext(
        message_id="msg_023",
        message_text="Important Information",
        sender_id="business_002",
        evidence_message_ids="message_0107;message_0029",
    )
    assert context.message_id == "msg_023"
    assert context.message_text == "Important Information"
    assert context.sender_id == "business_002"
    assert context.evidence_message_ids == "message_0107;message_0029"


def test_internal_assessment_can_be_constructed_with_explicit_values():
    assessment = InternalAssessment(
        action="mute",
        message_type="scam",
        confidence=0.9,
        rationale="matches known scam pattern",
        evidence_message_ids="message_0107",
    )
    assert assessment.action == "mute"
    assert assessment.message_type == "scam"
    assert assessment.confidence == 0.9
    assert assessment.rationale == "matches known scam pattern"
    assert assessment.evidence_message_ids == "message_0107"
