"""Atomic exact-schema output.csv generation and strict validation."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from notification_router.data import DatasetIndexes, DatasetTables
from notification_router.data.validators import OUTPUT_COLUMNS
from notification_router.models import Action, MessageType, OutputPrediction


@dataclass(frozen=True, slots=True)
class OutputValidationReport:
    """Submission-contract evidence for one generated output file."""

    path: str
    rows: int
    unique_message_ids: int
    evidence_ids: int
    evidence_validity_rate: float
    sha256: str
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _evidence_ids(value: str) -> tuple[str, ...]:
    if value == "none":
        return ()
    values = tuple(part.strip() for part in value.split(";"))
    if not values or any(not part or part == "none" for part in values):
        raise ValueError(f"Invalid evidence_message_ids value: {value!r}")
    if len(values) > 3 or len(values) != len(set(values)):
        raise ValueError(f"Evidence must contain 1-3 unique IDs: {value!r}")
    return values


def _validate_semantic_invariants(
    message_id: str, action: str, message_type: str
) -> None:
    if message_type in {MessageType.SCAM.value, MessageType.SPAM.value}:
        if action != Action.MUTE.value:
            raise ValueError(f"Unsafe message is not muted: {message_id}")
    if message_type == MessageType.URGENT.value and action != Action.NOTIFY.value:
        raise ValueError(f"Urgent message is not notified: {message_id}")
    if message_type == MessageType.PROMOTION.value and action == Action.NOTIFY.value:
        raise ValueError(f"Promotion must not interrupt: {message_id}")


def validate_predictions(
    predictions: Sequence[OutputPrediction],
    tables: DatasetTables,
    indexes: DatasetIndexes,
) -> None:
    """Reject incomplete, misordered, unsafe, or invalid in-memory predictions."""
    expected_ids = tables.messages["message_id"].astype(str).tolist()
    predicted_ids = [prediction.message_id for prediction in predictions]
    if predicted_ids != expected_ids:
        raise ValueError("Predictions must match messages.csv IDs and source order exactly")
    if len(predicted_ids) != len(set(predicted_ids)):
        raise ValueError("Predictions contain duplicate message_id values")

    for prediction in predictions:
        normalized_reason = " ".join(prediction.reason.split())
        if not normalized_reason:
            raise ValueError(f"Prediction reason is empty: {prediction.message_id}")
        evidence_ids = _evidence_ids(prediction.evidence_message_ids)
        user_id = indexes.target_messages[prediction.message_id]["user_id"]
        if any(
            evidence_id not in indexes.historical_messages
            or indexes.historical_messages[evidence_id]["user_id"] != user_id
            for evidence_id in evidence_ids
        ):
            raise ValueError(
                f"Evidence is missing or belongs to another user: {prediction.message_id}"
            )
        _validate_semantic_invariants(
            prediction.message_id,
            prediction.action.value,
            prediction.message_type.value,
        )


def _serialized_output(predictions: Sequence[OutputPrediction]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=OUTPUT_COLUMNS,
        lineterminator="\n",
        quoting=csv.QUOTE_MINIMAL,
    )
    writer.writeheader()
    for prediction in predictions:
        writer.writerow(
            {
                "message_id": prediction.message_id,
                "action": prediction.action.value,
                "message_type": prediction.message_type.value,
                "reason": " ".join(prediction.reason.split()),
                "confidence": f"{prediction.confidence:.2f}",
                "evidence_message_ids": prediction.evidence_message_ids,
            }
        )
    return buffer.getvalue()


def validate_output_file(
    path: Path,
    tables: DatasetTables,
    indexes: DatasetIndexes,
) -> OutputValidationReport:
    """Read a CSV back from disk and enforce the complete submission contract."""
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise ValueError("output.csv must be UTF-8 without a BOM")
    if b"\r\n" in raw:
        raise ValueError("output.csv must use deterministic LF line endings")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("output.csv is not valid UTF-8") from exc

    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != OUTPUT_COLUMNS:
        raise ValueError(f"Unexpected output columns: {tuple(reader.fieldnames or ())}")
    rows = list(reader)
    expected_ids = tables.messages["message_id"].astype(str).tolist()
    output_ids = [row["message_id"] for row in rows]
    if output_ids != expected_ids:
        raise ValueError("output.csv IDs or row order differ from messages.csv")
    if len(output_ids) != len(set(output_ids)):
        raise ValueError("output.csv contains duplicate message IDs")

    action_values = {action.value for action in Action}
    type_values = {message_type.value for message_type in MessageType}
    evidence_count = 0
    for row in rows:
        message_id = row["message_id"]
        if row["action"] not in action_values:
            raise ValueError(f"Invalid action for {message_id}: {row['action']!r}")
        if row["message_type"] not in type_values:
            raise ValueError(
                f"Invalid message_type for {message_id}: {row['message_type']!r}"
            )
        if not row["reason"].strip():
            raise ValueError(f"Empty reason for {message_id}")
        try:
            confidence = float(row["confidence"])
        except ValueError as exc:
            raise ValueError(f"Invalid confidence for {message_id}") from exc
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"Confidence outside [0, 1] for {message_id}")

        evidence_ids = _evidence_ids(row["evidence_message_ids"])
        evidence_count += len(evidence_ids)
        user_id = indexes.target_messages[message_id]["user_id"]
        if any(
            evidence_id not in indexes.historical_messages
            or indexes.historical_messages[evidence_id]["user_id"] != user_id
            for evidence_id in evidence_ids
        ):
            raise ValueError(f"Invalid evidence ownership for {message_id}")
        _validate_semantic_invariants(message_id, row["action"], row["message_type"])

    return OutputValidationReport(
        path=str(path.resolve()),
        rows=len(rows),
        unique_message_ids=len(set(output_ids)),
        evidence_ids=evidence_count,
        evidence_validity_rate=1.0,
        sha256=hashlib.sha256(raw).hexdigest(),
        size_bytes=len(raw),
    )


def write_output_csv(
    path: Path,
    predictions: Sequence[OutputPrediction],
    tables: DatasetTables,
    indexes: DatasetIndexes,
) -> OutputValidationReport:
    """Validate, atomically write, read back, and report one submission CSV."""
    validate_predictions(predictions, tables, indexes)
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(_serialized_output(predictions))
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return validate_output_file(path, tables, indexes)
