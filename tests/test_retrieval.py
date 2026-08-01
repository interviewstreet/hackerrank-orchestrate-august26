"""Personalized hybrid retrieval and evidence-validation tests."""

from __future__ import annotations

import pytest
from evaluation.metrics import evaluate_predictions
from notification_router.config import Settings
from notification_router.data import build_indexes, load_dataset
from notification_router.retrieval import EvidenceSelector, PersonalizedRetriever
from notification_router.routing.action_router import (
    BehavioralBaselineRouter,
    RetrievalBehaviorRouter,
)


@pytest.fixture(scope="module")
def retrieval_data():  # type: ignore[no-untyped-def]
    settings = Settings.from_environment()
    tables = load_dataset(settings)
    indexes = build_indexes(tables, settings)
    retriever = PersonalizedRetriever(indexes)
    selector = EvidenceSelector(indexes)
    router = RetrievalBehaviorRouter(retriever, selector)
    return tables, indexes, retriever, selector, router


def test_results_are_ranked_deterministically_and_user_scoped(retrieval_data) -> None:  # type: ignore[no-untyped-def]
    _, indexes, retriever, _, _ = retrieval_data
    context = indexes.context_for_sample("sample_msg_001")
    first = retriever.retrieve(context)
    second = retriever.retrieve(context)
    assert first == second
    assert [result.score for result in first] == sorted(
        (result.score for result in first), reverse=True
    )
    assert all(result.message["user_id"] == context.message["user_id"] for result in first)


def test_personal_candidates_require_same_sender(retrieval_data) -> None:  # type: ignore[no-untyped-def]
    _, indexes, retriever, _, _ = retrieval_data
    context = indexes.context_for_sample("sample_msg_052")
    results = retriever.retrieve(context)
    assert results
    assert all(
        result.message["sender_user_id"] == context.message["sender_user_id"]
        for result in results
    )


def test_unknown_personal_sender_selects_no_evidence(retrieval_data) -> None:  # type: ignore[no-untyped-def]
    _, indexes, retriever, selector, _ = retrieval_data
    context = indexes.context_for_sample("sample_msg_049")
    selection = selector.select(context, retriever.retrieve(context))
    assert selection.serialized == "none"


def test_selector_enforces_limit_uniqueness_and_ownership(retrieval_data) -> None:  # type: ignore[no-untyped-def]
    _, indexes, _, selector, _ = retrieval_data
    context = indexes.context_for_sample("sample_msg_001")
    assert selector.validate_message_ids(context, ("message_0001",))
    assert not selector.validate_message_ids(
        context, ("message_0001", "message_0001")
    )
    assert not selector.validate_message_ids(context, ("message_0002",))
    assert not selector.validate_message_ids(
        context,
        ("message_0001", "message_0129", "message_0189", "message_0269"),
    )


def test_augmented_media_text_can_retrieve_cross_entity_evidence(retrieval_data) -> None:  # type: ignore[no-untyped-def]
    _, indexes, retriever, selector, _ = retrieval_data
    context = indexes.context_for_sample("sample_msg_042")
    augmented = "Doctor says appointment is tomorrow morning. Bring prescription and reports."
    selection = selector.select(
        context,
        retriever.retrieve(context, augmented_text=augmented),
        augmented_text=augmented,
    )
    assert "message_0047" in selection.message_ids


def test_retrieval_improves_behavior_baseline(retrieval_data) -> None:  # type: ignore[no-untyped-def]
    tables, indexes, _, _, retrieval_router = retrieval_data
    baseline_router = BehavioralBaselineRouter()
    sample_ids = tables.sample_messages["message_id"].astype(str).tolist()
    baseline_predictions = [
        baseline_router.predict(indexes.context_for_sample(message_id))
        for message_id in sample_ids
    ]
    retrieval_predictions = [
        retrieval_router.predict(indexes.context_for_sample(message_id))
        for message_id in sample_ids
    ]
    baseline = evaluate_predictions(
        tables.sample_messages,
        baseline_predictions,
        indexes,
        strategy="behavior_only",
        runtime_seconds=0.0,
    )
    retrieval = evaluate_predictions(
        tables.sample_messages,
        retrieval_predictions,
        indexes,
        strategy="personalized_retrieval",
        runtime_seconds=0.0,
    )
    assert retrieval.action_accuracy == pytest.approx(0.9)
    assert retrieval.action_accuracy > baseline.action_accuracy
    assert retrieval.evidence_hit_rate == pytest.approx(0.892857)
    assert retrieval.evidence_hit_rate > baseline.evidence_hit_rate
    assert retrieval.evidence_none_accuracy == pytest.approx(0.5)
    assert retrieval.evidence_validity_rate == 1.0
    assert retrieval.multiclass_brier_score < baseline.multiclass_brier_score
    assert retrieval.expected_calibration_error < baseline.expected_calibration_error


def test_selector_prunes_weak_trailing_target_evidence(retrieval_data) -> None:  # type: ignore[no-untyped-def]
    tables, indexes, retriever, selector, _ = retrieval_data
    selections = [
        selector.select(
            indexes.context_for_target(message_id),
            retriever.retrieve(indexes.context_for_target(message_id)),
        )
        for message_id in tables.messages["message_id"].astype(str)
    ]
    assert sum(len(selection.results) == 3 for selection in selections) <= 70
    for selection in selections:
        if len(selection.results) < 2:
            continue
        top_score = selection.results[0].score
        assert all(
            result.score >= selector.trailing_score_floor
            or result.score >= top_score * selector.trailing_relative_floor
            for result in selection.results[1:]
        )
