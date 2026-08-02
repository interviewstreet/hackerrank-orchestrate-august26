"""Behavior-based tests for final submission output validation, atomic CSV
writing, and the optional broker-neutral JSONL routing handoff.

These tests exercise `code/router/output.py` through its public API only:

- `validate_submission_records(records, incoming_ids, history_ids)`
- `write_submission_csv(records, incoming_ids, history_ids, output_path)`
- `HandoffRecord` (construction-time validation)
- `write_handoff_jsonl(handoff_records, handoff_path)`

All data used is synthetic/fixture data. No repository `dataset/` files are
read and no repository `output.csv`/handoff file is ever written -- every
write target in this module is a `tmp_path` fixture path. No CLI, provider,
network, or broker behavior is exercised here.
"""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import fields

import pytest

from router.models import SubmissionRecord
from router.output import (
    CSV_FIELDNAMES,
    HANDOFF_SCHEMA_VERSION,
    HandoffRecord,
    HandoffValidationError,
    OutputValidationError,
    validate_submission_records,
    write_handoff_jsonl,
    write_submission_csv,
)

# ---------------------------------------------------------------------------
# Shared synthetic fixture data
# ---------------------------------------------------------------------------

_INCOMING_IDS = frozenset({"msg_001", "msg_002", "msg_003"})
_HISTORY_IDS = frozenset({"message_0001", "message_0002"})


def _record(
    message_id: str,
    action: str = "notify",
    message_type: str = "personal",
    reason: str = "synthetic test reason with real content",
    confidence: float = 0.9,
    evidence_message_ids: str = "none",
) -> SubmissionRecord:
    return SubmissionRecord(
        message_id=message_id,
        action=action,
        message_type=message_type,
        reason=reason,
        confidence=confidence,
        evidence_message_ids=evidence_message_ids,
    )


def _valid_records() -> list[SubmissionRecord]:
    return [
        _record("msg_001", evidence_message_ids="message_0001"),
        _record("msg_002", action="digest", message_type="event"),
        _record("msg_003", action="mute", message_type="spam", evidence_message_ids="message_0001;message_0002"),
    ]


# ---------------------------------------------------------------------------
# validate_submission_records
# ---------------------------------------------------------------------------


def test_validate_submission_records_accepts_a_complete_valid_set():
    # Must not raise.
    validate_submission_records(_valid_records(), _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_rejects_missing_id():
    records = [_record("msg_001"), _record("msg_002")]  # msg_003 missing
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_rejects_duplicate_id():
    records = [_record("msg_001"), _record("msg_001"), _record("msg_002"), _record("msg_003")]
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_rejects_extra_unexpected_id():
    records = _valid_records() + [_record("msg_999")]
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_rejects_evidence_id_not_in_history():
    records = [
        _record("msg_001", evidence_message_ids="message_9999"),
        _record("msg_002"),
        _record("msg_003"),
    ]
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def _bypass_construct_submission_record(**kwargs) -> SubmissionRecord:
    """Build a `SubmissionRecord` instance without running its own
    `__post_init__` validation, purely so this module's defense-in-depth
    evidence check (which re-validates independently of
    `router.models`'s already-disjoint id-namespace regexes) is
    exercised even though `SubmissionRecord` itself can never normally be
    constructed with a raw incoming id as evidence (the `msg_###` and
    `message_####` regexes are disjoint by construction)."""
    record = object.__new__(SubmissionRecord)
    for f in fields(SubmissionRecord):
        object.__setattr__(record, f.name, kwargs[f.name])
    return record


def test_validate_submission_records_rejects_raw_incoming_id_as_evidence():
    """An incoming msg_### id must never be accepted as evidence, even in
    a record that bypassed `SubmissionRecord`'s own construction-time
    validation -- this module's own evidence check is independent
    defense in depth, not a delegation back to `router.models`."""
    tampered = _bypass_construct_submission_record(
        message_id="msg_001",
        action="notify",
        message_type="personal",
        reason="synthetic test reason with real content",
        confidence=0.9,
        evidence_message_ids="msg_002",
    )
    records = [tampered, _record("msg_002"), _record("msg_003")]
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_rejects_bypass_invalid_action():
    """A bypass-constructed record with an invalid `action` must be
    independently rejected by this module's own validation -- it must
    never rely solely on `SubmissionRecord.__post_init__`, which a
    bypass-constructed instance skips entirely."""
    tampered = _bypass_construct_submission_record(
        message_id="msg_001",
        action="delete_everything",
        message_type="personal",
        reason="synthetic test reason with real content",
        confidence=0.9,
        evidence_message_ids="none",
    )
    records = [tampered, _record("msg_002"), _record("msg_003")]
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_rejects_bypass_invalid_message_type():
    tampered = _bypass_construct_submission_record(
        message_id="msg_001",
        action="notify",
        message_type="not_a_real_type",
        reason="synthetic test reason with real content",
        confidence=0.9,
        evidence_message_ids="none",
    )
    records = [tampered, _record("msg_002"), _record("msg_003")]
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_rejects_bypass_out_of_range_confidence():
    tampered = _bypass_construct_submission_record(
        message_id="msg_001",
        action="notify",
        message_type="personal",
        reason="synthetic test reason with real content",
        confidence=1.5,
        evidence_message_ids="none",
    )
    records = [tampered, _record("msg_002"), _record("msg_003")]
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_rejects_bypass_negative_confidence():
    tampered = _bypass_construct_submission_record(
        message_id="msg_001",
        action="notify",
        message_type="personal",
        reason="synthetic test reason with real content",
        confidence=-0.1,
        evidence_message_ids="none",
    )
    records = [tampered, _record("msg_002"), _record("msg_003")]
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_rejects_bypass_non_numeric_confidence():
    tampered = _bypass_construct_submission_record(
        message_id="msg_001",
        action="notify",
        message_type="personal",
        reason="synthetic test reason with real content",
        confidence="0.9",
        evidence_message_ids="none",
    )
    records = [tampered, _record("msg_002"), _record("msg_003")]
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_rejects_bypass_bool_confidence():
    """`bool` is a subclass of `int` in Python; a bypass-constructed
    record with a bool confidence must still be rejected as non-numeric
    for this field's purposes."""
    tampered = _bypass_construct_submission_record(
        message_id="msg_001",
        action="notify",
        message_type="personal",
        reason="synthetic test reason with real content",
        confidence=True,
        evidence_message_ids="none",
    )
    records = [tampered, _record("msg_002"), _record("msg_003")]
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_rejects_bypass_nan_confidence():
    tampered = _bypass_construct_submission_record(
        message_id="msg_001",
        action="notify",
        message_type="personal",
        reason="synthetic test reason with real content",
        confidence=math.nan,
        evidence_message_ids="none",
    )
    records = [tampered, _record("msg_002"), _record("msg_003")]
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_rejects_bypass_infinite_confidence():
    tampered = _bypass_construct_submission_record(
        message_id="msg_001",
        action="notify",
        message_type="personal",
        reason="synthetic test reason with real content",
        confidence=math.inf,
        evidence_message_ids="none",
    )
    records = [tampered, _record("msg_002"), _record("msg_003")]
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_rejects_non_submission_record_type():
    """A non-`SubmissionRecord` object in the record iterable must be
    rejected with the public `OutputValidationError`, and must never
    reach the writer/produce any write artifact."""

    class NotARecord:
        message_id = "msg_001"

    records = [NotARecord(), _record("msg_002"), _record("msg_003")]
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_write_submission_csv_rejects_non_submission_record_and_writes_nothing(tmp_path):
    output_path = tmp_path / "output.csv"

    class NotARecord:
        message_id = "msg_001"

    records = [NotARecord(), _record("msg_002"), _record("msg_003")]
    with pytest.raises(OutputValidationError):
        write_submission_csv(records, _INCOMING_IDS, _HISTORY_IDS, output_path)

    assert not output_path.exists()
    assert list(tmp_path.iterdir()) == []


def test_validate_submission_records_allows_none_evidence():
    records = [
        _record("msg_001", evidence_message_ids="none"),
        _record("msg_002", evidence_message_ids="none"),
        _record("msg_003", evidence_message_ids="none"),
    ]
    validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_rejects_empty_reason():
    """SubmissionRecord itself does not enforce a non-empty reason (only
    that it is a str), so the output-level validator must reject a blank
    or whitespace-only reason as not meaningful."""
    records = [
        SubmissionRecord(
            message_id="msg_001",
            action="notify",
            message_type="personal",
            reason="   ",
            confidence=0.5,
            evidence_message_ids="none",
        ),
        _record("msg_002"),
        _record("msg_003"),
    ]
    with pytest.raises(OutputValidationError):
        validate_submission_records(records, _INCOMING_IDS, _HISTORY_IDS)


def test_validate_submission_records_accepts_generic_iterables_and_sets():
    """incoming_ids/history_ids must be accepted as any generic
    iterable/set, not a specific dataset type."""
    validate_submission_records(
        iter(_valid_records()),
        incoming_ids=list(_INCOMING_IDS),
        history_ids=tuple(_HISTORY_IDS),
    )


# ---------------------------------------------------------------------------
# write_submission_csv: header/order, round-trip, atomicity
# ---------------------------------------------------------------------------


def test_write_submission_csv_header_and_order(tmp_path):
    output_path = tmp_path / "output.csv"
    write_submission_csv(_valid_records(), _INCOMING_IDS, _HISTORY_IDS, output_path)

    with output_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)

    assert header == [
        "message_id",
        "action",
        "message_type",
        "reason",
        "confidence",
        "evidence_message_ids",
    ]
    assert list(CSV_FIELDNAMES) == header


def test_write_submission_csv_round_trips_expected_rows(tmp_path):
    output_path = tmp_path / "output.csv"
    records = _valid_records()
    write_submission_csv(records, _INCOMING_IDS, _HISTORY_IDS, output_path)

    with output_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)

    assert len(rows) == 3
    by_id = {row["message_id"]: row for row in rows}
    assert by_id["msg_001"]["action"] == "notify"
    assert by_id["msg_001"]["message_type"] == "personal"
    assert by_id["msg_001"]["evidence_message_ids"] == "message_0001"
    assert by_id["msg_002"]["action"] == "digest"
    assert by_id["msg_002"]["message_type"] == "event"
    assert by_id["msg_002"]["evidence_message_ids"] == "none"
    assert by_id["msg_003"]["action"] == "mute"
    assert by_id["msg_003"]["evidence_message_ids"] == "message_0001;message_0002"
    # confidence round-trips as a numeric string.
    assert float(by_id["msg_001"]["confidence"]) == pytest.approx(0.9)


def test_write_submission_csv_rejects_invalid_set_and_leaves_target_absent(tmp_path):
    output_path = tmp_path / "output.csv"
    invalid_records = [_record("msg_001"), _record("msg_002")]  # msg_003 missing

    with pytest.raises(OutputValidationError):
        write_submission_csv(invalid_records, _INCOMING_IDS, _HISTORY_IDS, output_path)

    assert not output_path.exists()
    # No stray temp files left behind in the target directory either.
    assert list(tmp_path.iterdir()) == []


def test_write_submission_csv_leaves_existing_target_unchanged_on_failure(tmp_path):
    output_path = tmp_path / "output.csv"
    original_content = "message_id,action,message_type,reason,confidence,evidence_message_ids\nmsg_999,notify,personal,pre-existing,0.1,none\n"
    output_path.write_text(original_content, encoding="utf-8")

    invalid_records = [_record("msg_001"), _record("msg_002")]  # msg_003 missing
    with pytest.raises(OutputValidationError):
        write_submission_csv(invalid_records, _INCOMING_IDS, _HISTORY_IDS, output_path)

    assert output_path.read_text(encoding="utf-8") == original_content
    # Only the original target file exists; no leftover temp file.
    assert [p.name for p in tmp_path.iterdir()] == ["output.csv"]


def test_write_submission_csv_atomically_replaces_existing_target(tmp_path):
    output_path = tmp_path / "output.csv"
    output_path.write_text("stale content that must be fully replaced\n", encoding="utf-8")

    write_submission_csv(_valid_records(), _INCOMING_IDS, _HISTORY_IDS, output_path)

    content = output_path.read_text(encoding="utf-8")
    assert "stale content" not in content
    assert content.splitlines()[0] == "message_id,action,message_type,reason,confidence,evidence_message_ids"
    # No leftover temp file beside the target.
    assert [p.name for p in tmp_path.iterdir()] == ["output.csv"]


def test_write_submission_csv_no_temp_leftovers_on_success(tmp_path):
    output_path = tmp_path / "output.csv"
    write_submission_csv(_valid_records(), _INCOMING_IDS, _HISTORY_IDS, output_path)
    assert [p.name for p in tmp_path.iterdir()] == ["output.csv"]


def test_write_submission_csv_uses_os_replace_for_atomicity(tmp_path, monkeypatch):
    """Observable atomicity contract: the writer must perform its final
    swap via `os.replace` (not a plain open-for-write onto the target),
    so a concurrent reader never observes a partially written target."""
    output_path = tmp_path / "output.csv"
    calls = []
    real_replace = os.replace

    def _spy_replace(src, dst):
        calls.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _spy_replace)
    write_submission_csv(_valid_records(), _INCOMING_IDS, _HISTORY_IDS, output_path)

    assert len(calls) == 1
    src, dst = calls[0]
    assert dst == str(output_path)
    assert src != str(output_path)  # temp file, not the target itself


def test_write_submission_csv_atomic_cleanup_when_replace_fails(tmp_path, monkeypatch):
    """If the final atomic swap (`os.replace`) fails after the temp file
    has already been created and written, the exception must propagate,
    any pre-existing target must be left byte-for-byte unchanged, and no
    leftover temp file may remain in the target directory."""
    output_path = tmp_path / "output.csv"
    original_content = (
        "message_id,action,message_type,reason,confidence,evidence_message_ids\n"
        "msg_999,notify,personal,pre-existing,0.1,none\n"
    )
    output_path.write_text(original_content, encoding="utf-8")

    def _boom(src, dst):
        raise OSError("simulated os.replace failure")

    monkeypatch.setattr(os, "replace", _boom)

    with pytest.raises(OSError):
        write_submission_csv(_valid_records(), _INCOMING_IDS, _HISTORY_IDS, output_path)

    assert output_path.read_text(encoding="utf-8") == original_content
    assert [p.name for p in tmp_path.iterdir()] == ["output.csv"]


# ---------------------------------------------------------------------------
# HandoffRecord: construction-time validation
# ---------------------------------------------------------------------------


def _handoff_kwargs(**overrides):
    kwargs = dict(
        schema_version=HANDOFF_SCHEMA_VERSION,
        message_id="msg_001",
        top_level_domain="personal",
        topic_tags=("greeting",),
        action="notify",
        message_type="personal",
        confidence=0.9,
        risk_level="low",
        trust_level="high",
        policy_basis="baseline_action",
        correlation_id="corr-0001",
    )
    kwargs.update(overrides)
    return kwargs


def test_handoff_record_accepts_valid_fields():
    record = HandoffRecord(**_handoff_kwargs())
    assert record.schema_version == HANDOFF_SCHEMA_VERSION
    assert record.message_id == "msg_001"


def test_handoff_record_rejects_invalid_action():
    with pytest.raises(HandoffValidationError):
        HandoffRecord(**_handoff_kwargs(action="delete_everything"))


def test_handoff_record_rejects_invalid_message_type():
    with pytest.raises(HandoffValidationError):
        HandoffRecord(**_handoff_kwargs(message_type="not_a_real_type"))


def test_handoff_record_rejects_invalid_confidence():
    with pytest.raises(HandoffValidationError):
        HandoffRecord(**_handoff_kwargs(confidence=1.5))


def test_handoff_record_rejects_invalid_message_id():
    with pytest.raises(HandoffValidationError):
        HandoffRecord(**_handoff_kwargs(message_id="message_0001"))  # historical namespace, not incoming


def test_handoff_record_rejects_invalid_risk_level():
    with pytest.raises(HandoffValidationError):
        HandoffRecord(**_handoff_kwargs(risk_level="apocalyptic"))


def test_handoff_record_rejects_invalid_trust_level():
    with pytest.raises(HandoffValidationError):
        HandoffRecord(**_handoff_kwargs(trust_level="unknowable"))


def test_handoff_record_rejects_non_tuple_topic_tags_free_text():
    """topic_tags must be a bounded, finite collection of classification
    labels -- never a copy of raw message content."""
    with pytest.raises(HandoffValidationError):
        HandoffRecord(
            **_handoff_kwargs(
                topic_tags=("this looks like raw free-form message text, not a label",)
            )
        )


def test_handoff_record_rejects_unbounded_policy_basis():
    """policy_basis must be a bounded, safe rule identifier, not an
    arbitrary/raw rationale string."""
    with pytest.raises(HandoffValidationError):
        HandoffRecord(
            **_handoff_kwargs(
                policy_basis="Because the sender said urgent right now and the user asked to call back immediately regarding an accident, we notify."
            )
        )


def test_handoff_record_rejects_wrong_schema_version():
    with pytest.raises(HandoffValidationError):
        HandoffRecord(**_handoff_kwargs(schema_version="v99-not-real"))


# ---------------------------------------------------------------------------
# write_handoff_jsonl: one JSON object per line, deterministic, safe
# ---------------------------------------------------------------------------


def test_write_handoff_jsonl_writes_one_json_object_per_line(tmp_path):
    handoff_path = tmp_path / "routing-handoff.jsonl"
    records = [
        HandoffRecord(**_handoff_kwargs(message_id="msg_001")),
        HandoffRecord(**_handoff_kwargs(message_id="msg_002", action="digest", topic_tags=("event",))),
    ]
    write_handoff_jsonl(records, handoff_path)

    lines = handoff_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert parsed[0]["message_id"] == "msg_001"
    assert parsed[1]["message_id"] == "msg_002"

    required_keys = {
        "schema_version",
        "message_id",
        "top_level_domain",
        "topic_tags",
        "action",
        "message_type",
        "confidence",
        "risk_level",
        "trust_level",
        "policy_basis",
        "correlation_id",
    }
    for obj in parsed:
        assert required_keys.issubset(obj.keys())


def test_write_handoff_jsonl_never_includes_raw_media_or_body_fields(tmp_path):
    handoff_path = tmp_path / "routing-handoff.jsonl"
    record = HandoffRecord(**_handoff_kwargs())
    write_handoff_jsonl([record], handoff_path)

    line = handoff_path.read_text(encoding="utf-8").splitlines()[0]
    obj = json.loads(line)
    forbidden_keys = {
        "message_text",
        "raw_text",
        "body",
        "media_id",
        "media_url",
        "media_content",
        "credentials",
        "password",
        "token",
    }
    assert forbidden_keys.isdisjoint(obj.keys())


def test_write_handoff_jsonl_is_deterministic(tmp_path):
    handoff_path_1 = tmp_path / "one.jsonl"
    handoff_path_2 = tmp_path / "two.jsonl"
    records = [
        HandoffRecord(**_handoff_kwargs(message_id="msg_001")),
        HandoffRecord(**_handoff_kwargs(message_id="msg_002")),
    ]
    write_handoff_jsonl(records, handoff_path_1)
    write_handoff_jsonl(records, handoff_path_2)

    assert handoff_path_1.read_text(encoding="utf-8") == handoff_path_2.read_text(encoding="utf-8")


def test_write_handoff_jsonl_key_order_is_deterministic_within_a_line(tmp_path):
    handoff_path = tmp_path / "routing-handoff.jsonl"
    write_handoff_jsonl([HandoffRecord(**_handoff_kwargs())], handoff_path)
    line = handoff_path.read_text(encoding="utf-8").splitlines()[0]
    # Deterministic encoding: keys appear in the documented field order,
    # not an arbitrary/hash-dependent order.
    expected_order = [
        "schema_version",
        "message_id",
        "top_level_domain",
        "topic_tags",
        "action",
        "message_type",
        "confidence",
        "risk_level",
        "trust_level",
        "policy_basis",
        "correlation_id",
    ]
    parsed_keys = list(json.loads(line).keys())
    assert parsed_keys[: len(expected_order)] == expected_order


def test_write_handoff_jsonl_atomic_replace(tmp_path, monkeypatch):
    handoff_path = tmp_path / "routing-handoff.jsonl"
    handoff_path.write_text("stale\n", encoding="utf-8")
    calls = []
    real_replace = os.replace

    def _spy_replace(src, dst):
        calls.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _spy_replace)
    write_handoff_jsonl([HandoffRecord(**_handoff_kwargs())], handoff_path)

    assert len(calls) == 1
    content = handoff_path.read_text(encoding="utf-8")
    assert "stale" not in content
    assert [p.name for p in tmp_path.iterdir()] == ["routing-handoff.jsonl"]


def test_write_handoff_jsonl_rejects_non_handoff_record_and_writes_nothing(tmp_path):
    """A non-`HandoffRecord` object in the iterable must be rejected with
    the public `HandoffValidationError`, and must never produce a write
    artifact (not even a partial one)."""
    handoff_path = tmp_path / "routing-handoff.jsonl"

    class NotAHandoffRecord:
        message_id = "msg_001"

    records = [HandoffRecord(**_handoff_kwargs()), NotAHandoffRecord()]
    with pytest.raises(HandoffValidationError):
        write_handoff_jsonl(records, handoff_path)

    assert not handoff_path.exists()
    assert list(tmp_path.iterdir()) == []


def test_write_handoff_jsonl_atomic_cleanup_when_replace_fails(tmp_path, monkeypatch):
    """If the final atomic swap (`os.replace`) fails after the temp file
    has already been created and written, the exception must propagate,
    any pre-existing target must be left byte-for-byte unchanged, and no
    leftover temp file may remain in the target directory."""
    handoff_path = tmp_path / "routing-handoff.jsonl"
    original_content = "stale-but-preexisting\n"
    handoff_path.write_text(original_content, encoding="utf-8")

    def _boom(src, dst):
        raise OSError("simulated os.replace failure")

    monkeypatch.setattr(os, "replace", _boom)

    with pytest.raises(OSError):
        write_handoff_jsonl([HandoffRecord(**_handoff_kwargs())], handoff_path)

    assert handoff_path.read_text(encoding="utf-8") == original_content
    assert [p.name for p in tmp_path.iterdir()] == ["routing-handoff.jsonl"]
