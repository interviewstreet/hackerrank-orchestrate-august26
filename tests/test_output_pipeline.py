"""Atomic output generation and strict submission-contract tests."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from notification_router.config import Settings
from notification_router.data import build_indexes, load_dataset
from notification_router.data.validators import OUTPUT_COLUMNS
from notification_router.models import Action, MessageType
from notification_router.output import (
    DecisionTrace,
    EvidenceTrace,
    validate_output_file,
    validate_predictions,
    write_decision_traces,
    write_output_csv,
)
from notification_router.retrieval import EvidenceSelector, PersonalizedRetriever
from notification_router.routing import ContextualRouter, RetrievalBehaviorRouter


@pytest.fixture(scope="module")
def output_data():  # type: ignore[no-untyped-def]
    settings = Settings.from_environment()
    tables = load_dataset(settings)
    indexes = build_indexes(tables, settings)
    router = ContextualRouter(
        RetrievalBehaviorRouter(PersonalizedRetriever(indexes), EvidenceSelector(indexes))
    )
    predictions = [
        router.predict(indexes.context_for_target(message_id))
        for message_id in tables.messages["message_id"].astype(str)
    ]
    return tables, indexes, predictions


def test_writer_produces_exact_ordered_deterministic_csv(
    tmp_path: Path, output_data
) -> None:  # type: ignore[no-untyped-def]
    tables, indexes, predictions = output_data
    output_path = tmp_path / "output.csv"

    first = write_output_csv(output_path, predictions, tables, indexes)
    first_bytes = output_path.read_bytes()
    second = write_output_csv(output_path, predictions, tables, indexes)
    second_bytes = output_path.read_bytes()

    assert first.sha256 == second.sha256
    assert first_bytes == second_bytes
    assert b"\r\n" not in first_bytes
    assert first.rows == 110
    assert first.unique_message_ids == 110
    assert first.evidence_validity_rate == 1.0

    with output_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert tuple(reader.fieldnames or ()) == OUTPUT_COLUMNS
    assert [row["message_id"] for row in rows] == tables.messages[
        "message_id"
    ].astype(str).tolist()
    assert all(row["reason"] and "\n" not in row["reason"] for row in rows)
    assert all(len(row["confidence"].split(".")[-1]) == 2 for row in rows)


def test_prediction_validation_rejects_wrong_order(output_data) -> None:  # type: ignore[no-untyped-def]
    tables, indexes, predictions = output_data
    with pytest.raises(ValueError, match="source order"):
        validate_predictions(list(reversed(predictions)), tables, indexes)


def test_prediction_validation_rejects_cross_user_evidence(output_data) -> None:  # type: ignore[no-untyped-def]
    tables, indexes, predictions = output_data
    target = predictions[0]
    user_id = indexes.target_messages[target.message_id]["user_id"]
    wrong_evidence = next(
        message_id
        for message_id, message in indexes.historical_messages.items()
        if message["user_id"] != user_id
    )
    invalid = list(predictions)
    invalid[0] = target.model_copy(
        update={"evidence_message_ids": wrong_evidence}
    )
    with pytest.raises(ValueError, match="another user"):
        validate_predictions(invalid, tables, indexes)


def test_prediction_validation_rejects_semantic_invariant(output_data) -> None:  # type: ignore[no-untyped-def]
    tables, indexes, predictions = output_data
    invalid = list(predictions)
    invalid[0] = invalid[0].model_copy(
        update={"action": Action.DIGEST, "message_type": MessageType.URGENT}
    )
    with pytest.raises(ValueError, match="Urgent message"):
        validate_predictions(invalid, tables, indexes)


def test_file_validation_rejects_non_deterministic_line_endings(
    tmp_path: Path, output_data
) -> None:  # type: ignore[no-untyped-def]
    tables, indexes, predictions = output_data
    output_path = tmp_path / "output.csv"
    write_output_csv(output_path, predictions, tables, indexes)
    output_path.write_bytes(output_path.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError, match="LF line endings"):
        validate_output_file(output_path, tables, indexes)


def test_trace_writer_is_deterministic_jsonl(tmp_path: Path) -> None:
    trace = DecisionTrace(
        message_id="msg_test",
        base_action="digest",
        final_action="notify",
        message_type="urgent",
        rule="urgent_override",
        safety_flags=(),
        evidence=EvidenceTrace(
            source="personalized_retrieval",
            selected_ids=("message_0001",),
            selected_scores=(0.91,),
            support=1,
            agreement=1.0,
            top_score=0.91,
        ),
        contextual_confidence=0.92,
        final_confidence=0.92,
    )
    path = tmp_path / "traces.jsonl"
    write_decision_traces(path, (trace,))
    first = path.read_bytes()
    write_decision_traces(path, (trace,))
    assert path.read_bytes() == first
    assert b"\r\n" not in first
    assert b'"rule": "urgent_override"' in first
