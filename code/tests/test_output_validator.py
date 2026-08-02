from __future__ import annotations

from pathlib import Path

import pytest

from baseline import predict_messages
from data_loader import load_dataset
from output_validator import OutputValidationError, validate_output_file, validate_predictions, write_output
from schemas import MessageRecord, PredictionRow


DATASET = Path(__file__).resolve().parents[2] / "dataset"


def test_baseline_output_satisfies_contract(tmp_path: Path) -> None:
    bundle = load_dataset(DATASET)
    predictions = predict_messages(bundle, bundle.messages)

    validate_predictions(
        predictions,
        [message.message_id for message in bundle.messages],
        set(bundle.history_by_id),
    )
    output_path = tmp_path / "output.csv"
    write_output(output_path, predictions)
    validate_output_file(output_path, bundle)


def test_rejects_unknown_evidence_id() -> None:
    bundle = load_dataset(DATASET)
    prediction = PredictionRow(
        message_id=bundle.messages[0].message_id,
        action="digest",
        message_type="unknown",
        reason="Insufficient evidence for interruption.",
        confidence=0.5,
        evidence_message_ids=("not-a-real-message",),
    )

    with pytest.raises(OutputValidationError, match="Unknown evidence IDs"):
        validate_predictions(
            [prediction],
            [bundle.messages[0].message_id],
            set(bundle.history_by_id),
        )


def test_rejects_cross_user_evidence() -> None:
    bundle = load_dataset(DATASET)
    incoming = bundle.messages[0]
    cross_user = next(
        record.message.message_id
        for record in bundle.historical_records
        if record.message.user_id != incoming.user_id
    )
    prediction = PredictionRow(
        message_id=incoming.message_id,
        action="digest",
        message_type="unknown",
        reason="Safe fallback.",
        confidence=0.5,
        evidence_message_ids=(cross_user,),
    )
    with pytest.raises(OutputValidationError, match="Cross-user evidence"):
        validate_predictions(
            [prediction],
            [incoming.message_id],
            set(bundle.history_by_id),
            bundle=bundle,
        )


def test_rejects_more_than_three_evidence_ids() -> None:
    bundle = load_dataset(DATASET)
    incoming = bundle.messages[0]
    ids = tuple(
        record.message.message_id
        for record in bundle.historical_records
        if record.message.user_id == incoming.user_id and record.message.created_at < incoming.created_at
    )[:4]
    if len(ids) < 4:
        pytest.skip("fixture user does not have four earlier history rows")
    prediction = PredictionRow(
        message_id=incoming.message_id,
        action="digest",
        message_type="unknown",
        reason="Safe fallback.",
        confidence=0.5,
        evidence_message_ids=ids,
    )
    with pytest.raises(OutputValidationError, match="Too many evidence IDs"):
        validate_predictions(
            [prediction],
            [incoming.message_id],
            set(bundle.history_by_id),
            bundle=bundle,
        )


def test_rejects_future_evidence() -> None:
    from datetime import timedelta

    bundle = load_dataset(DATASET)
    historical = bundle.historical_records[0].message
    incoming = MessageRecord(
        message_id="synthetic-before-history",
        user_id=historical.user_id,
        conversation_type=historical.conversation_type,
        group_id=historical.group_id,
        business_id=historical.business_id,
        sender_user_id=historical.sender_user_id,
        created_at=historical.created_at - timedelta(minutes=1),
        message_text="Synthetic earlier message.",
        media_type=None,
        media_id=None,
        forwarded_count=0,
    )
    bundle.messages.append(incoming)
    prediction = PredictionRow(
        message_id=incoming.message_id,
        action="digest",
        message_type="unknown",
        reason="Safe fallback.",
        confidence=0.5,
        evidence_message_ids=(historical.message_id,),
    )
    with pytest.raises(OutputValidationError, match="Future evidence"):
        validate_predictions(
            [prediction],
            [incoming.message_id],
            set(bundle.history_by_id),
            bundle=bundle,
        )
