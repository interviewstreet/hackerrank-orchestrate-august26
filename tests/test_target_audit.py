"""Current target-set audit regression tests."""

from __future__ import annotations

from evaluation.target_audit import audit_targets, predict_targets
from notification_router.config import Settings
from notification_router.data import build_indexes, load_dataset
from notification_router.retrieval import EvidenceSelector, PersonalizedRetriever
from notification_router.routing import ContextualRouter, RetrievalBehaviorRouter


def test_current_target_audit_is_complete_and_deterministic() -> None:
    settings = Settings.from_environment()
    tables = load_dataset(settings)
    indexes = build_indexes(tables, settings)
    router = ContextualRouter(
        RetrievalBehaviorRouter(PersonalizedRetriever(indexes), EvidenceSelector(indexes))
    )
    first = predict_targets(tables, indexes, router)
    second = predict_targets(tables, indexes, router)
    first_audit = audit_targets(tables, indexes, first)
    second_audit = audit_targets(tables, indexes, second)

    assert first_audit["rows"] == 110
    assert first_audit["unique_message_ids"] == 110
    assert first_audit["prediction_sha256"] == second_audit["prediction_sha256"]
    assert first_audit["evidence"]["validity_rate"] == 1.0
    assert not first_audit["invariant_violations"]
