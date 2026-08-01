"""Production construction and execution of the strongest routing pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from notification_router.config import Settings
from notification_router.data import DatasetIndexes, DatasetTables
from notification_router.media import MediaSignal, build_media_processor
from notification_router.models import OutputPrediction
from notification_router.output.traces import DecisionTrace
from notification_router.retrieval import EvidenceSelector, PersonalizedRetriever
from notification_router.routing import (
    ContextualRouter,
    MultimodalRouter,
    RetrievalBehaviorRouter,
)


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Ordered target predictions and the media signals used to produce them."""

    predictions: tuple[OutputPrediction, ...]
    media_signals: tuple[MediaSignal, ...]
    traces: tuple[DecisionTrace, ...]


def build_production_router(
    settings: Settings, indexes: DatasetIndexes
) -> MultimodalRouter:
    """Construct the strongest production router without evaluation dependencies."""
    retrieval = RetrievalBehaviorRouter(
        PersonalizedRetriever(indexes), EvidenceSelector(indexes)
    )
    return MultimodalRouter(
        ContextualRouter(retrieval),
        build_media_processor(settings),
    )


def predict_target_messages(
    tables: DatasetTables,
    indexes: DatasetIndexes,
    router: MultimodalRouter,
) -> PipelineResult:
    """Predict targets in exact messages.csv order and preserve media audit signals."""
    results = [
        router.predict_with_trace(indexes.context_for_target(message_id))
        for message_id in tables.messages["message_id"].astype(str)
    ]
    return PipelineResult(
        predictions=tuple(prediction for prediction, _, _ in results),
        media_signals=tuple(signal for _, signal, _ in results),
        traces=tuple(trace for _, _, trace in results),
    )
