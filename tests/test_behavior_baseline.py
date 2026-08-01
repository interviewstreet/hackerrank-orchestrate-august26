"""Behavior inference, baseline routing, and evaluation regression tests."""

from __future__ import annotations

from collections import Counter

import pytest
from evaluation.error_analysis import collect_errors
from evaluation.metrics import evaluate_predictions
from notification_router.config import Settings
from notification_router.data import build_indexes, load_dataset
from notification_router.features.behavior import infer_historical_outcome
from notification_router.models import Action
from notification_router.routing.action_router import BehavioralBaselineRouter


@pytest.fixture(scope="module")
def baseline_data():  # type: ignore[no-untyped-def]
    settings = Settings.from_environment()
    tables = load_dataset(settings)
    indexes = build_indexes(tables, settings)
    router = BehavioralBaselineRouter()
    predictions = [
        router.predict(indexes.context_for_sample(message_id))
        for message_id in tables.sample_messages["message_id"].astype(str)
    ]
    return tables, indexes, predictions


def test_historical_behavior_cluster_counts(baseline_data) -> None:  # type: ignore[no-untyped-def]
    tables, indexes, _ = baseline_data
    counts = Counter()
    for message in tables.message_history.to_dict(orient="records"):
        event = indexes.events_by_message[str(message["message_id"])]
        counts[infer_historical_outcome(message, event).action] += 1
    assert counts == Counter({Action.NOTIFY: 153, Action.DIGEST: 125, Action.MUTE: 134})


def test_sample_context_excludes_all_labels(baseline_data) -> None:  # type: ignore[no-untyped-def]
    _, indexes, _ = baseline_data
    message = indexes.context_for_sample("sample_msg_001").message
    assert not {"action", "message_type", "reason", "confidence", "evidence_message_ids"} & set(
        message
    )


def test_baseline_is_deterministic_and_complete(baseline_data) -> None:  # type: ignore[no-untyped-def]
    tables, indexes, predictions = baseline_data
    router = BehavioralBaselineRouter()
    repeated = [
        router.predict(indexes.context_for_sample(message_id))
        for message_id in tables.sample_messages["message_id"].astype(str)
    ]
    assert [item.model_dump() for item in predictions] == [
        item.model_dump() for item in repeated
    ]
    assert len(predictions) == 30


def test_baseline_evidence_is_valid_and_user_owned(baseline_data) -> None:  # type: ignore[no-untyped-def]
    _, indexes, predictions = baseline_data
    for prediction in predictions:
        user_id = indexes.sample_messages[prediction.message_id]["user_id"]
        evidence_ids = {
            value
            for value in prediction.evidence_message_ids.split(";")
            if value != "none"
        }
        assert len(evidence_ids) <= 3
        assert all(value in indexes.historical_messages for value in evidence_ids)
        assert all(
            indexes.historical_messages[value]["user_id"] == user_id
            for value in evidence_ids
        )


def test_behavior_only_metric_regression(baseline_data) -> None:  # type: ignore[no-untyped-def]
    tables, indexes, predictions = baseline_data
    report = evaluate_predictions(
        tables.sample_messages,
        predictions,
        indexes,
        strategy="behavior_only",
        runtime_seconds=0.0,
    )
    assert report.rows == 30
    assert report.action_accuracy == pytest.approx(0.866667)
    assert report.message_type_accuracy == pytest.approx(0.133333)
    assert report.evidence_hit_rate == pytest.approx(0.5)
    assert report.evidence_none_accuracy == 0.0
    assert report.evidence_validity_rate == 1.0
    assert report.reason_coverage == 1.0
    assert report.multiclass_brier_score == pytest.approx(0.234917)
    assert report.expected_calibration_error == pytest.approx(0.079333)


def test_error_analysis_is_compact_and_aligned(baseline_data) -> None:  # type: ignore[no-untyped-def]
    tables, _, predictions = baseline_data
    errors = collect_errors(tables.sample_messages, predictions)
    assert errors
    assert all(error["message_id"].startswith("sample_msg_") for error in errors)
    assert all("expected_action" in error and "predicted_action" in error for error in errors)


def test_evaluator_rejects_missing_prediction(baseline_data) -> None:  # type: ignore[no-untyped-def]
    tables, indexes, predictions = baseline_data
    with pytest.raises(ValueError, match="row counts differ"):
        evaluate_predictions(
            tables.sample_messages,
            predictions[:-1],
            indexes,
            strategy="broken",
            runtime_seconds=0.0,
        )
