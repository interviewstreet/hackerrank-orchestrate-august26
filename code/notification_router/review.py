from __future__ import annotations

from dataclasses import dataclass, replace

from notification_router.intent import SemanticSignals
from notification_router.policy import PolicyDecision
from notification_router.reasons import base_reason
from notification_router.uncertainty import UncertaintyAssessment


@dataclass(frozen=True)
class ReviewResult:
    decision: PolicyDecision
    triggered: bool
    changed: bool
    review_reason: str = "not_needed"
    passes: int = 0


def review_ambiguous_decision(
    decision: PolicyDecision,
    semantic: SemanticSignals,
    uncertainty: UncertaintyAssessment,
    has_content: bool,
) -> ReviewResult:
    ambiguous = bool(semantic.ambiguities) or uncertainty.score >= 0.4
    if not ambiguous:
        return ReviewResult(decision=decision, triggered=False, changed=False)

    if (
        semantic.suspicious_language
        and decision.risk >= 0.3
        and decision.action != "mute"
    ):
        revised = replace(
            decision,
            action="mute",
            message_type="scam",
            rule_id="ambiguity_safety_mute",
            reason=base_reason("ambiguity_safety_mute", has_content),
        )
        return ReviewResult(
            decision=revised,
            triggered=True,
            changed=True,
            review_reason="ambiguous_suspicious_content",
            passes=1,
        )

    if (
        decision.action == "notify"
        and decision.urgency < 0.65
        and (
            semantic.primary_type is None
            and semantic.requested_action is None
            and not semantic.direct_request
        )
    ):
        revised = replace(
            decision,
            action="digest",
            rule_id="ambiguity_digest",
            reason=base_reason("ambiguity_digest", has_content),
        )
        return ReviewResult(
            decision=revised,
            triggered=True,
            changed=True,
            review_reason="unclear_notify_intent",
            passes=1,
        )

    return ReviewResult(
        decision=decision,
        triggered=True,
        changed=False,
        review_reason="reviewed_no_change",
        passes=1,
    )
