"""
Router Agent

Makes routing decisions for messages: notify, digest, or mute.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from code.models.context import MessageContext
from code.models.entities import ConversationType
from code.agents.safety_agent import SafetyResult


class RoutingAction(str, Enum):
    NOTIFY = "notify"
    DIGEST = "digest"
    MUTE = "mute"


@dataclass
class RoutingDecision:
    """Routing decision for a message."""

    message_id: str
    action: RoutingAction
    message_type: str
    reason: str
    confidence: float
    evidence_message_ids: str

    def to_csv_row(self) -> dict:
        return {
            "message_id": self.message_id,
            "action": self.action.value,
            "message_type": self.message_type,
            "reason": self.reason,
            "confidence": round(self.confidence, 2),
            "evidence_message_ids": self.evidence_message_ids,
        }


class RouterAgent:
    """Makes routing decisions based on context and safety analysis."""

    def __init__(self):
        pass

    def route(
        self,
        context: MessageContext,
        safety: SafetyResult,
        evidence_id: Optional[str] = None,
    ) -> RoutingDecision:
        """Route a message based on context and safety analysis."""
        message = context.message
        features = context.features

        # Determine message type
        message_type = self._classify_message_type(context, safety)

        # Determine action and reason
        action, reason, confidence = self._decide_action(context, safety, message_type)

        return RoutingDecision(
            message_id=message.message_id,
            action=action,
            message_type=message_type,
            reason=reason,
            confidence=confidence,
            evidence_message_ids=evidence_id or "none",
        )

    def _classify_message_type(
        self, context: MessageContext, safety: SafetyResult
    ) -> str:
        """Classify the message type."""
        if safety.is_scam:
            return "scam"
        if safety.is_spam:
            return "spam"

        message = context.message
        text = (message.message_text or "").lower()

        # Check conversation type
        if message.conversation_type == ConversationType.BUSINESS:
            if any(kw in text for kw in ["order", "delivery", "shipped", "tracking"]):
                return "business_update"
            if any(kw in text for kw in ["offer", "sale", "discount", "promo"]):
                return "promotion"
            return "business_update"

        # Personal/group message classification
        if any(kw in text for kw in ["urgent", "emergency", "asap", "important"]):
            return "urgent"
        if any(kw in text for kw in ["payment", "paid", "transfer", "upi", "money"]):
            return "payment"
        if any(kw in text for kw in ["meeting", "event", "party", "wedding", "invite"]):
            return "event"
        if any(kw in text for kw in ["hi", "hello", "hey", "good morning", "good night"]):
            return "greeting"
        if message.forwarded_count and message.forwarded_count > 0:
            return "forward"

        return "personal"

    def _decide_action(
        self,
        context: MessageContext,
        safety: SafetyResult,
        message_type: str,
    ) -> tuple[RoutingAction, str, float]:
        """Decide routing action with reason and confidence."""
        message = context.message
        features = context.features

        # === PRIORITY OVERRIDES (always apply) ===

        # P1: Scam always muted, regardless of any preference
        if safety.is_scam:
            conf = self._calc_confidence(0.9, safety, features)
            return RoutingAction.MUTE, "scam_blocked", conf

        # P2: Family emergency always notifies
        if safety.has_family_emergency:
            conf = self._calc_confidence(0.9, safety, features)
            return RoutingAction.NOTIFY, "family_emergency", conf

        # P3: OTP from verified business always notifies
        if safety.has_otp_reminder:
            conf = self._calc_confidence(0.85, safety, features)
            return RoutingAction.NOTIFY, "otp_from_verified", conf

        # P4: Payment reminder from known business notifies
        if safety.has_payment_reminder:
            conf = self._calc_confidence(0.85, safety, features)
            return RoutingAction.NOTIFY, "payment_reminder", conf

        # P5: Direct mention in group notifies
        if safety.has_direct_mention and context.group_context:
            conf = self._calc_confidence(0.8, safety, features)
            return RoutingAction.NOTIFY, "mentioned_in_group", conf

        # === MUTE RULES ===

        # Spam detected
        if safety.is_spam:
            conf = self._calc_confidence(0.85, safety, features)
            return RoutingAction.MUTE, "spam_blocked", conf

        # User muted this group
        if context.is_from_muted_group:
            return RoutingAction.MUTE, "group_muted", 0.95

        # User opted out of this business
        if context.is_from_opted_out_business:
            return RoutingAction.MUTE, "opted_out", 0.95

        # === NOTIFY RULES ===

        # Urgent content
        if message_type == "urgent":
            conf = self._calc_confidence(0.85, safety, features)
            return RoutingAction.NOTIFY, "urgent", conf

        # Close contact
        if features and features.relationship_strength > 0.7:
            conf = self._calc_confidence(0.8, safety, features)
            return RoutingAction.NOTIFY, "close_contact", conf

        # Admin to admin in group
        if context.group_context and context.group_context.is_user_admin:
            if context.group_context.is_sender_admin:
                conf = self._calc_confidence(0.85, safety, features)
                return RoutingAction.NOTIFY, "admin_message", conf

        # Payment message
        if message_type == "payment":
            conf = self._calc_confidence(0.8, safety, features)
            return RoutingAction.NOTIFY, "payment", conf

        # === DIGEST RULES ===

        # Promotions
        if message_type == "promotion":
            conf = self._calc_confidence(0.85, safety, features)
            return RoutingAction.DIGEST, "promotion", conf

        # Greetings
        if message_type == "greeting":
            conf = self._calc_confidence(0.75, safety, features)
            return RoutingAction.DIGEST, "greeting", conf

        # Forwards
        if message_type == "forward":
            conf = self._calc_confidence(0.7, safety, features)
            return RoutingAction.DIGEST, "forwarded", conf

        # High notification load
        if features and features.notification_load > 0.7:
            conf = self._calc_confidence(0.7, safety, features)
            return RoutingAction.DIGEST, "high_load", conf

        # === CONTEXT-BASED FALLBACK ===
        if features:
            scores = [
                (RoutingAction.NOTIFY, features.notify_score, "likely_wanted"),
                (RoutingAction.DIGEST, features.digest_score, "low_priority"),
                (RoutingAction.MUTE, features.mute_score, "low_interest"),
            ]
            best = max(scores, key=lambda x: x[1])
            if best[1] > 0.4:
                conf = self._calc_confidence(best[1] + 0.3, safety, features)
                return best[0], best[2], conf

        # === DEFAULTS ===
        if message.conversation_type == ConversationType.BUSINESS:
            return RoutingAction.DIGEST, "business", 0.6

        return RoutingAction.NOTIFY, "personal", 0.6

    def _calc_confidence(
        self,
        base: float,
        safety: SafetyResult,
        features,
    ) -> float:
        """Calculate confidence combining safety, context, and media scores."""
        conf = base

        # Boost from safety certainty
        if safety.combined_score > 0.7:
            conf += 0.05
        elif safety.combined_score > 0.5:
            conf += 0.02

        # Boost from context features
        if features:
            if features.relationship_strength > 0.5:
                conf += 0.03
            if features.sender_trust_score > 0.7:
                conf += 0.02

        # Boost from media analysis
        if safety.media_confidence > 0.8:
            conf += 0.03

        return min(0.98, round(conf, 2))
