"""Action, type, evidence, calibration, runtime, and contract metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from notification_router.data.indexes import DatasetIndexes
from notification_router.models import Action, OutputPrediction


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Leaderboard-aligned metrics for one strategy."""

    strategy: str
    rows: int
    action_accuracy: float
    message_type_accuracy: float
    evidence_hit_rate: float
    evidence_none_accuracy: float
    evidence_validity_rate: float
    reason_coverage: float
    mean_confidence: float
    multiclass_brier_score: float
    expected_calibration_error: float
    runtime_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _evidence_ids(value: str) -> set[str]:
    return {item for item in value.split(";") if item and item != "none"}


def _multiclass_brier(expected: list[str], predictions: list[OutputPrediction]) -> float:
    actions = tuple(action.value for action in Action)
    scores: list[float] = []
    for actual, prediction in zip(expected, predictions, strict=True):
        remaining = (1.0 - prediction.confidence) / (len(actions) - 1)
        probabilities = {
            action: prediction.confidence if action == prediction.action.value else remaining
            for action in actions
        }
        scores.append(
            sum((probabilities[action] - float(action == actual)) ** 2 for action in actions)
        )
    return float(np.mean(scores))


def _calibration_error(
    correctness: np.ndarray, confidence: np.ndarray, *, bins: int = 10
) -> float:
    error = 0.0
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        lower, upper = boundaries[index], boundaries[index + 1]
        mask = (confidence >= lower) & (
            confidence <= upper if index == bins - 1 else confidence < upper
        )
        if not mask.any():
            continue
        error += float(mask.mean()) * abs(float(correctness[mask].mean() - confidence[mask].mean()))
    return error


def evaluate_predictions(
    expected: pd.DataFrame,
    predictions: list[OutputPrediction],
    indexes: DatasetIndexes,
    *,
    strategy: str,
    runtime_seconds: float,
) -> EvaluationReport:
    """Validate prediction alignment and compute leaderboard-relevant metrics."""
    if len(expected) != len(predictions):
        raise ValueError("Expected and predicted row counts differ")
    predicted_ids = [prediction.message_id for prediction in predictions]
    if len(predicted_ids) != len(set(predicted_ids)):
        raise ValueError("Predictions contain duplicate message_id values")

    prediction_by_id = {prediction.message_id: prediction for prediction in predictions}
    expected_ids = expected["message_id"].astype(str).tolist()
    if set(prediction_by_id) != set(expected_ids):
        raise ValueError("Expected and predicted message_id sets differ")
    aligned = [prediction_by_id[message_id] for message_id in expected_ids]

    expected_actions = expected["action"].astype(str).tolist()
    expected_types = expected["message_type"].astype(str).tolist()
    action_correct = np.array(
        [
            prediction.action.value == actual
            for prediction, actual in zip(aligned, expected_actions, strict=True)
        ]
    )
    type_correct = np.array(
        [
            prediction.message_type.value == actual
            for prediction, actual in zip(aligned, expected_types, strict=True)
        ]
    )

    evidence_hits: list[bool] = []
    evidence_none_matches: list[bool] = []
    evidence_valid: list[bool] = []
    for row, prediction in zip(expected.to_dict(orient="records"), aligned, strict=True):
        predicted_evidence = _evidence_ids(prediction.evidence_message_ids)
        expected_evidence = _evidence_ids(str(row["evidence_message_ids"]))
        if expected_evidence:
            evidence_hits.append(bool(predicted_evidence & expected_evidence))
        else:
            evidence_none_matches.append(not predicted_evidence)
        evidence_valid.append(
            all(
                evidence_id in indexes.historical_messages
                and indexes.historical_messages[evidence_id]["user_id"] == row["user_id"]
                for evidence_id in predicted_evidence
            )
        )

    confidence = np.array([prediction.confidence for prediction in aligned], dtype=float)
    return EvaluationReport(
        strategy=strategy,
        rows=len(aligned),
        action_accuracy=round(float(action_correct.mean()), 6),
        message_type_accuracy=round(float(type_correct.mean()), 6),
        evidence_hit_rate=round(float(np.mean(evidence_hits)) if evidence_hits else 1.0, 6),
        evidence_none_accuracy=round(
            float(np.mean(evidence_none_matches)) if evidence_none_matches else 1.0, 6
        ),
        evidence_validity_rate=round(float(np.mean(evidence_valid)), 6),
        reason_coverage=round(float(np.mean([bool(item.reason.strip()) for item in aligned])), 6),
        mean_confidence=round(float(confidence.mean()), 6),
        multiclass_brier_score=round(_multiclass_brier(expected_actions, aligned), 6),
        expected_calibration_error=round(
            _calibration_error(action_correct.astype(float), confidence), 6
        ),
        runtime_seconds=round(runtime_seconds, 6),
    )
