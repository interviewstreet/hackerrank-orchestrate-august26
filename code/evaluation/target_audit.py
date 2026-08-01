"""Unlabeled target-set integrity and coverage audit."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Protocol

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.config import Settings  # noqa: E402
from notification_router.data import (  # noqa: E402
    DatasetIndexes,
    DatasetTables,
    MessageContext,
    build_indexes,
    load_dataset,
)
from notification_router.features.metadata import extract_metadata_features  # noqa: E402
from notification_router.media import MediaSignal, build_media_processor  # noqa: E402
from notification_router.models import MessageType, OutputPrediction  # noqa: E402
from notification_router.retrieval import EvidenceSelector, PersonalizedRetriever  # noqa: E402
from notification_router.routing import (  # noqa: E402
    ContextualRouter,
    MultimodalRouter,
    RetrievalBehaviorRouter,
)
from notification_router.safety.detector import assess_safety  # noqa: E402


class PredictionRouter(Protocol):
    """Minimal router interface used by deterministic target prediction."""

    def predict(self, context: MessageContext) -> OutputPrediction: ...


def build_current_router(
    settings: Settings, indexes: DatasetIndexes
) -> MultimodalRouter:
    """Construct the strongest currently implemented router."""
    contextual = ContextualRouter(
        RetrievalBehaviorRouter(PersonalizedRetriever(indexes), EvidenceSelector(indexes))
    )
    return MultimodalRouter(contextual, build_media_processor(settings))


def predict_targets(
    tables: DatasetTables, indexes: DatasetIndexes, router: PredictionRouter
) -> list[OutputPrediction]:
    """Predict every target row in source-file order."""
    return [
        router.predict(indexes.context_for_target(message_id))
        for message_id in tables.messages["message_id"].astype(str)
    ]


def _prediction_hash(predictions: list[OutputPrediction]) -> str:
    payload = json.dumps(
        [prediction.model_dump(mode="json") for prediction in predictions],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def audit_targets(
    tables: DatasetTables,
    indexes: DatasetIndexes,
    predictions: list[OutputPrediction],
    media_signals: dict[str, MediaSignal] | None = None,
) -> dict[str, Any]:
    """Audit invariants and surface unlabeled coverage risks."""
    if len(predictions) != len(tables.messages):
        raise ValueError("Target prediction row count mismatch")

    action_counts = Counter(prediction.action.value for prediction in predictions)
    type_counts = Counter(prediction.message_type.value for prediction in predictions)
    media_counts: dict[str, Counter[str]] = defaultdict(Counter)
    conversation_actions: dict[str, Counter[str]] = defaultdict(Counter)
    confidences = [prediction.confidence for prediction in predictions]
    evidence_none = 0
    evidence_total = 0
    evidence_valid = 0
    invariant_violations: list[dict[str, str]] = []
    low_confidence: list[dict[str, Any]] = []
    unknown_types: list[str] = []
    safety_messages: list[dict[str, Any]] = []
    media_messages: list[dict[str, Any]] = []
    missing_media = 0

    for prediction in predictions:
        context = indexes.context_for_target(prediction.message_id)
        message = context.message
        media_type = str(message["media_type"]) or "text"
        conversation_type = str(message["conversation_type"])
        media_counts[media_type][prediction.action.value] += 1
        conversation_actions[conversation_type][prediction.action.value] += 1

        evidence_ids = tuple(
            value
            for value in prediction.evidence_message_ids.split(";")
            if value and value != "none"
        )
        if not evidence_ids:
            evidence_none += 1
        evidence_total += len(evidence_ids)
        evidence_valid += sum(
            value in indexes.historical_messages
            and indexes.historical_messages[value]["user_id"] == message["user_id"]
            for value in evidence_ids
        )

        if prediction.confidence < 0.75:
            low_confidence.append(
                {
                    "message_id": prediction.message_id,
                    "confidence": prediction.confidence,
                    "action": prediction.action.value,
                    "message_type": prediction.message_type.value,
                }
            )
        if prediction.message_type == MessageType.UNKNOWN:
            unknown_types.append(prediction.message_id)

        signal = (media_signals or {}).get(prediction.message_id)
        text = " ".join(
            part
            for part in (
                str(message["message_text"]),
                signal.routing_text if signal and signal.available else "",
            )
            if part
        )
        metadata = extract_metadata_features(context, text)
        safety = assess_safety(context, text, metadata)
        if safety.flags:
            safety_messages.append(
                {
                    "message_id": prediction.message_id,
                    "flags": list(safety.flags),
                    "action": prediction.action.value,
                    "message_type": prediction.message_type.value,
                }
            )

        if prediction.message_type in (MessageType.SCAM, MessageType.SPAM):
            if prediction.action.value != "mute":
                invariant_violations.append(
                    {"message_id": prediction.message_id, "issue": "unsafe_not_muted"}
                )
        if prediction.message_type == MessageType.URGENT and prediction.action.value != "notify":
            invariant_violations.append(
                {"message_id": prediction.message_id, "issue": "urgent_not_notified"}
            )
        if prediction.message_type == MessageType.PROMOTION and prediction.action.value == "notify":
            invariant_violations.append(
                {"message_id": prediction.message_id, "issue": "promotion_notified"}
            )

        if media_type != "text":
            if signal is None or not signal.available:
                missing_media += 1
            media_messages.append(
                {
                    "message_id": prediction.message_id,
                    "media_type": media_type,
                    "media_id": str(message["media_id"]),
                    "caption_chars": len(str(message["message_text"]).strip()),
                    "action": prediction.action.value,
                    "message_type": prediction.message_type.value,
                    "confidence": prediction.confidence,
                    "extraction_status": signal.status if signal else "not_run",
                    "extraction_quality": signal.quality if signal else 0.0,
                    "language": signal.language if signal else "",
                    "conflict": signal.conflict if signal else False,
                    "cache_hit": signal.cache_hit if signal else False,
                    "extracted_text": signal.extracted_text if signal else "",
                }
            )

    media_summary = {
        media_type: dict(sorted(counts.items()))
        for media_type, counts in sorted(media_counts.items())
    }
    conversation_summary = {
        conversation: dict(sorted(counts.items()))
        for conversation, counts in sorted(conversation_actions.items())
    }
    return {
        "rows": len(predictions),
        "unique_message_ids": len({prediction.message_id for prediction in predictions}),
        "prediction_sha256": _prediction_hash(predictions),
        "actions": dict(sorted(action_counts.items())),
        "message_types": dict(sorted(type_counts.items())),
        "media_actions": media_summary,
        "conversation_actions": conversation_summary,
        "confidence": {
            "minimum": min(confidences),
            "mean": round(mean(confidences), 6),
            "maximum": max(confidences),
            "below_0_75": len(low_confidence),
        },
        "evidence": {
            "none_rows": evidence_none,
            "selected_ids": evidence_total,
            "valid_ids": evidence_valid,
            "validity_rate": evidence_valid / evidence_total if evidence_total else 1.0,
        },
        "unknown_type_rows": len(unknown_types),
        "unknown_type_message_ids": unknown_types,
        "safety_flagged_rows": safety_messages,
        "media_rows_without_extracted_content": missing_media,
        "media_predictions": media_messages,
        "low_confidence_predictions": low_confidence,
        "invariant_violations": invariant_violations,
    }


def main() -> int:
    """Print the current target audit as deterministic JSON."""
    settings = Settings.from_environment()
    tables = load_dataset(settings)
    indexes = build_indexes(tables, settings)
    router = build_current_router(settings, indexes)
    results = [
        router.predict_with_signal(indexes.context_for_target(message_id))
        for message_id in tables.messages["message_id"].astype(str)
    ]
    predictions = [prediction for prediction, _ in results]
    signals = {prediction.message_id: signal for prediction, signal in results}
    print(json.dumps(audit_targets(tables, indexes, predictions, signals), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
