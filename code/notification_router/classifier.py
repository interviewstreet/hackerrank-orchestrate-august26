from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from notification_router.confidence import (
    ActionScores,
    ConfidenceBreakdown,
    calibrate_confidence,
    score_actions,
)
from notification_router.context import DatasetContext, get_context
from notification_router.evidence import (
    EvidenceSelection,
    select_supporting_evidence,
)
from notification_router.policy import PolicyDecision, apply_policy
from notification_router.reasons import render_reason
from notification_router.review import ReviewResult, review_ambiguous_decision
from notification_router.routing_context import (
    MessageRoutingContext,
    build_routing_context,
)


@dataclass(frozen=True)
class ClassificationTrace:
    output: Dict[str, Any]
    context: MessageRoutingContext
    initial_decision: PolicyDecision
    review: ReviewResult
    evidence: EvidenceSelection
    action_scores: ActionScores
    confidence: ConfidenceBreakdown


def classify_message_with_trace(
    message: Dict[str, Any],
    context: Optional[DatasetContext] = None,
) -> ClassificationTrace:
    dataset = context or get_context()
    routing = build_routing_context(message, dataset)
    semantic = routing.semantic
    context_features = routing.features

    initial_decision = apply_policy(
        semantic=semantic,
        context=context_features,
        conversation_type=routing.conversation_type,
        media_type=routing.media.media_type,
        has_content=routing.has_content,
    )
    review = review_ambiguous_decision(
        initial_decision,
        semantic,
        routing.uncertainty,
        routing.has_content,
    )
    decision = review.decision
    evidence_selection = select_supporting_evidence(
        context_features.evidence,
        decision.rule_id,
    )

    action_scores = score_actions(
        urgency=decision.urgency,
        usefulness=decision.usefulness,
        risk=decision.risk,
        is_promotion=semantic.is_promotion,
        forwarded_count=context_features.forwarded_count,
    )
    confidence = calibrate_confidence(
        action=decision.action,
        scores=action_scores,
        evidence_strength=(
            context_features.evidence.strength
            if evidence_selection.message_ids
            else 0.0
        ),
        context_coverage=context_features.context_coverage,
        has_content=routing.has_content,
        urgency=decision.urgency,
        risk=decision.risk,
        uncertainty_penalty=routing.uncertainty.confidence_penalty,
        confidence_cap=routing.uncertainty.confidence_cap,
    )
    output = {
        "message_id": message.get("message_id"),
        "action": decision.action,
        "message_type": decision.message_type,
        "reason": render_reason(
            decision.rule_id,
            routing.has_content,
            evidence_selection,
        ),
        "confidence": round(confidence.value, 2),
        "evidence_message_ids": evidence_selection.serialized_ids,
    }
    return ClassificationTrace(
        output=output,
        context=routing,
        initial_decision=initial_decision,
        review=review,
        evidence=evidence_selection,
        action_scores=action_scores,
        confidence=confidence,
    )


def classify_message(
    message: Dict[str, Any],
    context: Optional[DatasetContext] = None,
) -> Dict[str, Any]:
    return classify_message_with_trace(message, context).output


def generate_output(
    messages: List[Dict[str, Any]],
    context: Optional[DatasetContext] = None,
) -> List[Dict[str, Any]]:
    context = context or get_context()
    return [classify_message(message, context) for message in messages]
