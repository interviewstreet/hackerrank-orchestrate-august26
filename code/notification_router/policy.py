from __future__ import annotations

from dataclasses import dataclass

from notification_router.features import ContextFeatures
from notification_router.intent import SemanticSignals
from notification_router.reasons import base_reason


@dataclass(frozen=True)
class PolicyDecision:
    action: str
    message_type: str
    reason: str
    rule_id: str
    urgency: float
    usefulness: float
    risk: float


def _initial_message_type(
    semantic: SemanticSignals,
    context: ContextFeatures,
    conversation_type: str,
    media_type: str,
) -> str:
    if semantic.primary_type:
        return semantic.primary_type
    if context.forwarded_count >= 3:
        return "forward"
    if conversation_type in {"personal", "group"} or media_type == "voice":
        return "personal"
    return "unknown"


def apply_policy(
    semantic: SemanticSignals,
    context: ContextFeatures,
    conversation_type: str,
    media_type: str,
    has_content: bool,
) -> PolicyDecision:
    urgency = context.urgency_adjustment + semantic.urgency_adjustment
    usefulness = (
        context.usefulness_adjustment
        + semantic.usefulness_adjustment
    )
    risk = context.risk_adjustment + semantic.risk_adjustment
    if semantic.is_promotion and context.promotions_allowed is False:
        usefulness -= 0.15

    message_type = _initial_message_type(
        semantic,
        context,
        conversation_type,
        media_type,
    )

    if risk >= 0.8:
        return PolicyDecision(
            action="mute",
            message_type="scam",
            reason=base_reason("safety_gate", has_content),
            rule_id="safety_gate",
            urgency=urgency,
            usefulness=usefulness,
            risk=risk,
        )

    if semantic.is_promotion:
        action = "digest" if usefulness >= 0.0 else "mute"
        return PolicyDecision(
            action=action,
            message_type="promotion",
            reason=base_reason(
                "preference_digest"
                if action == "digest"
                else "preference_mute",
                has_content,
            ),
            rule_id=(
                "preference_digest"
                if action == "digest"
                else "preference_mute"
            ),
            urgency=urgency,
            usefulness=usefulness,
            risk=risk,
        )

    if semantic.is_greeting and urgency < 0.25 and risk < 0.2:
        return PolicyDecision(
            action="digest",
            message_type="greeting",
            reason=base_reason("default_digest", has_content),
            rule_id="default_digest",
            urgency=urgency,
            usefulness=usefulness,
            risk=risk,
        )

    if urgency >= 0.45:
        if context.in_quiet_hours and urgency < 0.65:
            return PolicyDecision(
                action="digest",
                message_type=message_type,
                reason=base_reason("quiet_hours_digest", has_content),
                rule_id="quiet_hours_digest",
                urgency=urgency,
                usefulness=usefulness,
                risk=risk,
            )
        if (
            message_type in {"personal", "unknown"}
            and semantic.primary_type != "personal"
        ) or (
            conversation_type != "business"
            and message_type == "payment"
        ):
            message_type = "urgent"
        return PolicyDecision(
            action="notify",
            message_type=message_type,
            reason=base_reason("urgency_notify", has_content),
            rule_id="urgency_notify",
            urgency=urgency,
            usefulness=usefulness,
            risk=risk,
        )

    if usefulness >= 0.0:
        return PolicyDecision(
            action="digest",
            message_type=message_type,
            reason=base_reason("default_digest", has_content),
            rule_id="default_digest",
            urgency=urgency,
            usefulness=usefulness,
            risk=risk,
        )

    if context.forwarded_count >= 5 and (
        message_type in {"personal", "unknown"}
        or (
            message_type == "forward"
            and semantic.suspicious_language
        )
    ):
        message_type = "spam"
    elif message_type not in {"forward", "greeting", "promotion"}:
        message_type = "unknown"
    if (
        not has_content
        and conversation_type == "business"
        and risk >= 0.35
    ):
        message_type = "spam"
    return PolicyDecision(
        action="mute",
        message_type=message_type,
        reason=base_reason("default_mute", has_content),
        rule_id="default_mute",
        urgency=urgency,
        usefulness=usefulness,
        risk=risk,
    )
