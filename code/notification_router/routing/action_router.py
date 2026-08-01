"""Personalized notify, digest, and mute decision engine."""

from __future__ import annotations

from notification_router.data.indexes import HistoricalMessage, MessageContext
from notification_router.features.behavior import (
    BehaviorProfile,
    build_behavior_profile,
    conversation_entity,
)
from notification_router.features.metadata import extract_metadata_features
from notification_router.media.fusion import MediaProcessor, MediaSignal
from notification_router.models import Action, MessageType, OutputPrediction
from notification_router.output.confidence import (
    contextual_confidence,
    media_confidence,
)
from notification_router.output.reasons import decision_reason
from notification_router.output.traces import DecisionTrace, EvidenceTrace
from notification_router.retrieval import EvidenceSelector, PersonalizedRetriever
from notification_router.routing.message_type import classify_message_type
from notification_router.safety.detector import assess_safety


def _pairs(items: list[HistoricalMessage]) -> list[tuple[object, object]]:
    return [(item.message, item.event) for item in items]


def _baseline_message_type(context: MessageContext) -> MessageType:
    conversation_type = str(context.message["conversation_type"])
    if conversation_type == "personal":
        return MessageType.PERSONAL
    if conversation_type == "business":
        return MessageType.BUSINESS_UPDATE
    return MessageType.UNKNOWN


def _confidence(profile: BehaviorProfile, level: str) -> float:
    support_factor = min(profile.support / 3, 1.0)
    base = 0.52 + 0.23 * profile.agreement + 0.15 * support_factor
    penalty = {"entity": 0.0, "conversation": 0.04, "user": 0.08}[level]
    return round(max(0.5, min(0.95, base - penalty)), 2)


def _reason(profile: BehaviorProfile, level: str) -> str:
    scope = {
        "entity": "this sender or conversation",
        "conversation": "similar conversation types",
        "user": "the user's overall history",
    }[level]
    return (
        f"Historical behavior for {scope} most often maps to {profile.action.value} "
        f"({profile.support}/{profile.total} matching interactions)."
    )


class BehavioralBaselineRouter:
    """Behavior-only baseline used as the first measurable strategy."""

    def predict(self, context: MessageContext) -> OutputPrediction:
        """Predict using entity, conversation-type, then user-level behavior."""
        target_entity = conversation_entity(context.message)
        history = list(context.historical_messages)

        candidates = [
            item for item in history if conversation_entity(item.message) == target_entity
        ]
        level = "entity"
        if not candidates:
            conversation_type = str(context.message["conversation_type"])
            candidates = [
                item
                for item in history
                if str(item.message["conversation_type"]) == conversation_type
            ]
            level = "conversation"
        if not candidates:
            candidates = history
            level = "user"

        profile = build_behavior_profile(_pairs(candidates))
        evidence = ";".join(profile.evidence_message_ids) or "none"
        return OutputPrediction(
            message_id=str(context.message["message_id"]),
            action=profile.action,
            message_type=_baseline_message_type(context),
            reason=_reason(profile, level),
            confidence=_confidence(profile, level),
            evidence_message_ids=evidence,
        )


class RetrievalBehaviorRouter:
    """Use personalized hybrid retrieval before behavior aggregation."""

    def __init__(self, retriever: PersonalizedRetriever, selector: EvidenceSelector) -> None:
        self.retriever = retriever
        self.selector = selector
        self.fallback = BehavioralBaselineRouter()

    def predict_with_trace(
        self, context: MessageContext, *, augmented_text: str = ""
    ) -> tuple[OutputPrediction, EvidenceTrace]:
        """Predict and expose the exact validated evidence aggregate."""
        ranked = self.retriever.retrieve(context, augmented_text=augmented_text)
        evidence = self.selector.select(context, ranked, augmented_text=augmented_text)
        if not evidence.results:
            fallback = self.fallback.predict(context)
            prediction = fallback.model_copy(update={"evidence_message_ids": "none"})
            return prediction, EvidenceTrace(
                source="behavior_fallback",
                selected_ids=(),
                selected_scores=(),
                support=0,
                agreement=0.0,
                top_score=0.0,
            )

        outcome_weights: dict[str, float] = {}
        total_weight = 0.0
        for result in evidence.results:
            outcome = build_behavior_profile([(result.message, result.event)])
            weight = max(result.score, 0.01)
            outcome_weights[outcome.action.value] = (
                outcome_weights.get(outcome.action.value, 0.0) + weight
            )
            total_weight += weight
        tie_order = (Action.DIGEST, Action.NOTIFY, Action.MUTE)
        action = max(
            tie_order,
            key=lambda candidate: (
                outcome_weights.get(candidate.value, 0.0),
                -tie_order.index(candidate),
            ),
        )
        agreement = outcome_weights[action.value] / total_weight if total_weight else 0.0
        top_score = evidence.results[0].score
        confidence = round(min(0.95, 0.55 + 0.22 * agreement + 0.18 * min(top_score, 1.0)), 2)
        reason = (
            f"The most relevant same-user history supports {action.value} "
            f"({len(evidence.results)} validated precedents, weighted agreement {agreement:.0%})."
        )
        prediction = OutputPrediction(
            message_id=str(context.message["message_id"]),
            action=action,
            message_type=_baseline_message_type(context),
            reason=reason,
            confidence=confidence,
            evidence_message_ids=evidence.serialized,
        )
        trace = EvidenceTrace(
            source="personalized_retrieval",
            selected_ids=evidence.message_ids,
            selected_scores=tuple(round(result.score, 6) for result in evidence.results),
            support=len(evidence.results),
            agreement=round(agreement, 6),
            top_score=round(top_score, 6),
        )
        return prediction, trace

    def predict(self, context: MessageContext, *, augmented_text: str = "") -> OutputPrediction:
        """Predict from the behavior of the most relevant historical messages."""
        prediction, _ = self.predict_with_trace(context, augmented_text=augmented_text)
        return prediction


class ContextualRouter:
    """Add narrow metadata, safety, and independent type overrides to retrieval."""

    def __init__(self, retrieval_router: RetrievalBehaviorRouter) -> None:
        self.retrieval_router = retrieval_router

    def predict_with_trace(
        self, context: MessageContext, *, augmented_text: str = ""
    ) -> tuple[OutputPrediction, DecisionTrace]:
        """Apply contextual rules and return an inspectable decision trace."""
        text = " ".join(
            part for part in (str(context.message["message_text"]), augmented_text) if part
        )
        metadata = extract_metadata_features(context, text)
        safety = assess_safety(context, text, metadata)
        message_type = classify_message_type(context, text, metadata, safety)
        base, evidence_trace = self.retrieval_router.predict_with_trace(
            context, augmented_text=augmented_text
        )

        action = base.action
        rule = "personalized_history"
        if safety.unsafe:
            action = Action.MUTE
            rule = "safety_override"
        elif message_type == MessageType.PROMOTION and metadata.promotions_opted_out:
            action = Action.MUTE
            rule = "promotion_opt_out"
        elif metadata.direct_mention and metadata.action_request:
            action = Action.NOTIFY
            rule = "direct_request"
        elif message_type == MessageType.URGENT:
            action = Action.NOTIFY
            rule = "urgent_override"
        elif message_type == MessageType.PROMOTION and action == Action.NOTIFY:
            action = Action.DIGEST
            rule = "promotion_digest"
        elif metadata.quiet_hours and action == Action.NOTIFY:
            action = Action.DIGEST
            rule = "quiet_hours"
        elif message_type == MessageType.UNKNOWN:
            rule = "unknown_sender"

        confidence = contextual_confidence(
            base_confidence=base.confidence,
            rule=rule,
            message_type=message_type,
            safety_confidence=safety.confidence,
        )
        reason = decision_reason(
            rule=rule,
            action=action,
            support=evidence_trace.support,
            agreement=evidence_trace.agreement,
            evidence_source=evidence_trace.source,
            safety_flags=safety.flags,
        )

        prediction = base.model_copy(
            update={
                "action": action,
                "message_type": message_type,
                "reason": reason,
                "confidence": round(confidence, 2),
            }
        )
        trace = DecisionTrace(
            message_id=prediction.message_id,
            base_action=base.action.value,
            final_action=prediction.action.value,
            message_type=prediction.message_type.value,
            rule=rule,
            safety_flags=safety.flags,
            evidence=evidence_trace,
            contextual_confidence=prediction.confidence,
            final_confidence=prediction.confidence,
        )
        return prediction, trace

    def predict(self, context: MessageContext, *, augmented_text: str = "") -> OutputPrediction:
        """Apply safety first, then high-precision interruption overrides."""
        prediction, _ = self.predict_with_trace(context, augmented_text=augmented_text)
        return prediction


class MultimodalRouter:
    """Extract media content before applying the contextual routing stack."""

    def __init__(
        self, contextual_router: ContextualRouter, media_processor: MediaProcessor
    ) -> None:
        self.contextual_router = contextual_router
        self.media_processor = media_processor

    def predict_with_trace(
        self, context: MessageContext
    ) -> tuple[OutputPrediction, MediaSignal, DecisionTrace]:
        """Predict with the media signal and complete decision trace."""
        signal = self.media_processor.process(context)
        prediction, trace = self.contextual_router.predict_with_trace(
            context,
            augmented_text=signal.routing_text if signal.available else "",
        )
        confidence = media_confidence(
            prediction.confidence,
            media_type=signal.media_type,
            status=signal.status,
            quality=signal.quality,
            conflict=signal.conflict,
            message_type=prediction.message_type,
        )
        prediction = prediction.model_copy(update={"confidence": confidence})
        return prediction, signal, trace.with_media(
            final_confidence=confidence,
            media_type=signal.media_type,
            media_status=signal.status,
            media_quality=signal.quality,
            media_conflict=signal.conflict,
        )

    def predict_with_signal(
        self, context: MessageContext
    ) -> tuple[OutputPrediction, MediaSignal]:
        """Predict and return the exact media signal used for auditability."""
        prediction, signal, _ = self.predict_with_trace(context)
        return prediction, signal

    def predict(self, context: MessageContext) -> OutputPrediction:
        """Predict one message using its caption plus extracted media content."""
        prediction, _ = self.predict_with_signal(context)
        return prediction
