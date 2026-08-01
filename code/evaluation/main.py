"""Evaluation entry point for sample metrics and ablations."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.config import Settings  # noqa: E402
from notification_router.data import build_indexes, load_dataset  # noqa: E402
from notification_router.media import build_media_processor  # noqa: E402
from notification_router.retrieval import EvidenceSelector, PersonalizedRetriever  # noqa: E402
from notification_router.routing.action_router import (  # noqa: E402
    BehavioralBaselineRouter,
    ContextualRouter,
    MultimodalRouter,
    RetrievalBehaviorRouter,
)

from evaluation.error_analysis import collect_errors  # noqa: E402
from evaluation.metrics import evaluate_predictions  # noqa: E402


def main() -> int:
    """Evaluate the deterministic behavior-only baseline on solved samples."""
    settings = Settings.from_environment()
    tables = load_dataset(settings)
    indexes = build_indexes(tables, settings)
    sample_ids = tables.sample_messages["message_id"].astype(str).tolist()

    baseline_router = BehavioralBaselineRouter()
    baseline_started = perf_counter()
    baseline_predictions = [
        baseline_router.predict(indexes.context_for_sample(message_id))
        for message_id in sample_ids
    ]
    baseline_runtime = perf_counter() - baseline_started
    baseline_report = evaluate_predictions(
        tables.sample_messages,
        baseline_predictions,
        indexes,
        strategy="behavior_only",
        runtime_seconds=baseline_runtime,
    )

    retrieval_started = perf_counter()
    retrieval_router = RetrievalBehaviorRouter(
        PersonalizedRetriever(indexes), EvidenceSelector(indexes)
    )
    retrieval_predictions = [
        retrieval_router.predict(indexes.context_for_sample(message_id))
        for message_id in tables.sample_messages["message_id"].astype(str)
    ]
    retrieval_runtime = perf_counter() - retrieval_started
    retrieval_report = evaluate_predictions(
        tables.sample_messages,
        retrieval_predictions,
        indexes,
        strategy="personalized_retrieval",
        runtime_seconds=retrieval_runtime,
    )

    contextual_started = perf_counter()
    contextual_router = ContextualRouter(retrieval_router)
    contextual_predictions = [
        contextual_router.predict(indexes.context_for_sample(message_id))
        for message_id in sample_ids
    ]
    contextual_runtime = perf_counter() - contextual_started
    contextual_report = evaluate_predictions(
        tables.sample_messages,
        contextual_predictions,
        indexes,
        strategy="contextual_text",
        runtime_seconds=contextual_runtime,
    )
    errors = collect_errors(tables.sample_messages, contextual_predictions)

    multimodal_started = perf_counter()
    multimodal_router = MultimodalRouter(
        contextual_router, build_media_processor(settings)
    )
    multimodal_results = [
        multimodal_router.predict_with_signal(indexes.context_for_sample(message_id))
        for message_id in sample_ids
    ]
    multimodal_runtime = perf_counter() - multimodal_started
    multimodal_predictions = [prediction for prediction, _ in multimodal_results]
    multimodal_report = evaluate_predictions(
        tables.sample_messages,
        multimodal_predictions,
        indexes,
        strategy="multimodal",
        runtime_seconds=multimodal_runtime,
    )
    multimodal_errors = collect_errors(tables.sample_messages, multimodal_predictions)
    media_signals = [
        {
            "message_id": prediction.message_id,
            "media_type": signal.media_type,
            "media_id": signal.media_id,
            "status": signal.status,
            "quality": signal.quality,
            "language": signal.language,
            "conflict": signal.conflict,
            "cache_hit": signal.cache_hit,
            "extracted_text": signal.extracted_text,
        }
        for prediction, signal in multimodal_results
        if signal.media_type != "text"
    ]
    print(
        json.dumps(
            {
                "strategies": [
                    baseline_report.to_dict(),
                    retrieval_report.to_dict(),
                    contextual_report.to_dict(),
                    multimodal_report.to_dict(),
                ],
                "contextual_errors": errors,
                "multimodal_errors": multimodal_errors,
                "sample_media_signals": media_signals,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
