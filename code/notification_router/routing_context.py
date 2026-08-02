from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from notification_router.context import DatasetContext
from notification_router.features import (
    ContextFeatures,
    extract_context_features,
)
from notification_router.intent import SemanticSignals
from notification_router.media import MediaContent, extract_media_content
from notification_router.media_intent import (
    MediaIntentAnalysis,
    analyze_media_intent,
)
from notification_router.uncertainty import (
    UncertaintyAssessment,
    assess_uncertainty,
)


@dataclass(frozen=True)
class MessageRoutingContext:
    message_id: str
    conversation_type: str
    media: MediaContent
    media_intent: MediaIntentAnalysis
    semantic: SemanticSignals
    features: ContextFeatures
    uncertainty: UncertaintyAssessment
    has_content: bool


def build_routing_context(
    message: Dict[str, Any],
    dataset: DatasetContext,
) -> MessageRoutingContext:
    media = extract_media_content(message, dataset)
    conversation_type = str(message.get("conversation_type") or "")
    media_intent = analyze_media_intent(media, conversation_type)
    semantic = media_intent.merged
    enriched_message = dict(message)
    enriched_message["message_text"] = media_intent.interpreted_text
    features = extract_context_features(
        enriched_message,
        dataset,
        semantic.primary_type,
    )
    uncertainty = assess_uncertainty(
        media,
        media_intent,
        semantic,
        features,
    )
    return MessageRoutingContext(
        message_id=str(message.get("message_id") or ""),
        conversation_type=conversation_type,
        media=media,
        media_intent=media_intent,
        semantic=semantic,
        features=features,
        uncertainty=uncertainty,
        has_content=bool(media_intent.interpreted_text.strip()),
    )
