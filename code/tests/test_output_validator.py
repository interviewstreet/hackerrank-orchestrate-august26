from __future__ import annotations

from pathlib import Path

import pytest

from baseline import predict_messages
from data_loader import load_dataset
from output_validator import OutputValidationError, validate_output_file, validate_predictions, write_output
from schemas import PredictionRow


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
