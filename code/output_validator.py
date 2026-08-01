from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from config import ALLOWED_ACTIONS, ALLOWED_MESSAGE_TYPES, OUTPUT_COLUMNS
from schemas import DatasetBundle, PredictionRow


class OutputValidationError(ValueError):
    """Raised when predictions do not satisfy the submission contract."""


def validate_predictions(
    predictions: Iterable[PredictionRow],
    expected_message_ids: Iterable[str],
    valid_evidence_ids: set[str],
) -> list[PredictionRow]:
    predictions = list(predictions)
    expected_ids = list(expected_message_ids)
    actual_ids = [prediction.message_id for prediction in predictions]

    if len(actual_ids) != len(set(actual_ids)):
        raise OutputValidationError("Predictions contain duplicate message_id values")
    if set(actual_ids) != set(expected_ids) or len(actual_ids) != len(expected_ids):
        missing = sorted(set(expected_ids) - set(actual_ids))
        extra = sorted(set(actual_ids) - set(expected_ids))
        raise OutputValidationError(f"Prediction IDs do not match input IDs; missing={missing[:5]}, extra={extra[:5]}")

    for prediction in predictions:
        if prediction.action not in ALLOWED_ACTIONS:
            raise OutputValidationError(f"Invalid action for {prediction.message_id}: {prediction.action}")
        if prediction.message_type not in ALLOWED_MESSAGE_TYPES:
            raise OutputValidationError(
                f"Invalid message_type for {prediction.message_id}: {prediction.message_type}"
            )
        if not prediction.reason.strip():
            raise OutputValidationError(f"Blank reason for {prediction.message_id}")
        if not 0.0 <= prediction.confidence <= 1.0:
            raise OutputValidationError(f"Confidence outside 0-1 for {prediction.message_id}")
        invalid_evidence = set(prediction.evidence_message_ids) - valid_evidence_ids
        if invalid_evidence:
            raise OutputValidationError(
                f"Unknown evidence IDs for {prediction.message_id}: {sorted(invalid_evidence)}"
            )

    return predictions


def write_output(path: str | Path, predictions: Iterable[PredictionRow]) -> None:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for prediction in predictions:
            writer.writerow(prediction.to_csv_dict())


def validate_output_file(path: str | Path, bundle: DatasetBundle) -> None:
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != OUTPUT_COLUMNS:
            raise OutputValidationError(
                f"Incorrect output columns/order: expected {OUTPUT_COLUMNS}, got {reader.fieldnames}"
            )
        rows = list(reader)

    input_ids = [message.message_id for message in bundle.messages]
    output_ids = [row["message_id"] for row in rows]
    if output_ids != input_ids:
        raise OutputValidationError("Output rows must preserve the messages.csv row order")

    for row in rows:
        if row["action"] not in ALLOWED_ACTIONS:
            raise OutputValidationError(f"Invalid action in output file: {row}")
        if row["message_type"] not in ALLOWED_MESSAGE_TYPES:
            raise OutputValidationError(f"Invalid message_type in output file: {row}")
        try:
            confidence = float(row["confidence"])
        except ValueError as exc:
            raise OutputValidationError(f"Invalid confidence in output file: {row}") from exc
        if not 0.0 <= confidence <= 1.0:
            raise OutputValidationError(f"Confidence outside 0-1 in output file: {row}")
        evidence = row["evidence_message_ids"].strip()
        if not evidence:
            raise OutputValidationError(f"Blank evidence_message_ids: {row['message_id']}")
        if evidence != "none":
            unknown = set(evidence.split(";")) - set(bundle.history_by_id)
            if unknown:
                raise OutputValidationError(f"Unknown evidence IDs in output: {sorted(unknown)}")
