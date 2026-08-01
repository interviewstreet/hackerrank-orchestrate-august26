"""
Safety Agent

Detects scam, spam, and unsafe content in messages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from code.models.context import MessageContext
from code.media.models import MediaAnalysisResult


@dataclass
class SafetyResult:
    """Safety analysis result."""

    is_scam: bool = False
    is_spam: bool = False
    scam_score: float = 0.0
    spam_score: float = 0.0
    reasons: list[str] = None
    # Priority signals
    has_direct_mention: bool = False
    has_otp_reminder: bool = False
    has_payment_reminder: bool = False
    has_family_emergency: bool = False
    media_confidence: float = 0.0

    def __post_init__(self):
        if self.reasons is None:
            self.reasons = []

    @property
    def is_unsafe(self) -> bool:
        return self.is_scam or self.is_spam

    @property
    def combined_score(self) -> float:
        return max(self.scam_score, self.spam_score)

    @property
    def has_priority_signal(self) -> bool:
        return (self.has_direct_mention or self.has_otp_reminder or
                self.has_payment_reminder or self.has_family_emergency)


class SafetyAgent:
    """Detects unsafe content in messages."""

    def __init__(self):
        self._scam_keywords = {
            "otp", "pin", "password", "verify", "blocked", "suspended",
            "lottery", "winner", "prize", "claim", "urgent", "immediately",
            "transfer", "bank", "account", "kyc", "aadhar", "pan",
        }
        self._spam_keywords = {
            "free", "offer", "discount", "sale", "click", "subscribe",
            "limited time", "act now", "congratulations", "selected",
        }

    def analyze(
        self,
        context: MessageContext,
        media_result: Optional[MediaAnalysisResult] = None,
    ) -> SafetyResult:
        """Analyze message for safety issues."""
        reasons = []
        scam_score = 0.0
        spam_score = 0.0

        message = context.message
        text = (message.message_text or "").lower()
        user = context.user_context.user

        # Detect priority signals
        has_direct_mention = self._check_direct_mention(text, user.user_id)
        has_otp_reminder = self._check_otp_reminder(text, context)
        has_payment_reminder = self._check_payment_reminder(text, context)
        has_family_emergency = self._check_family_emergency(text)

        # Check text for scam keywords
        scam_hits = sum(1 for kw in self._scam_keywords if kw in text)
        if scam_hits > 0:
            scam_score += min(0.4, scam_hits * 0.1)
            if scam_hits >= 2:
                reasons.append("suspicious_keywords")

        # Check text for spam keywords
        spam_hits = sum(1 for kw in self._spam_keywords if kw in text)
        if spam_hits > 0:
            spam_score += min(0.3, spam_hits * 0.1)
            if spam_hits >= 2:
                reasons.append("promotional_keywords")

        # Check media analysis
        media_confidence = 0.0
        if media_result:
            media_confidence = getattr(media_result, 'confidence', 0.7)
            if media_result.scam_score > 0.3:
                scam_score += media_result.scam_score * 0.5
                reasons.append("suspicious_media")

        # Check sender trust
        if context.sender_context.trust_score < 0.3:
            scam_score += 0.2
            reasons.append("untrusted_sender")

        # Check forwarded messages
        if message.forwarded_count and message.forwarded_count > 3:
            spam_score += 0.3
            reasons.append("viral_forward")

        # Check if from opted-out business
        if context.is_from_opted_out_business:
            spam_score += 0.4
            reasons.append("opted_out")

        # Unknown business with no relationship
        if context.sender_context.is_business:
            rel = context.sender_context.relationship_with_user
            if rel is None:
                scam_score += 0.2
                reasons.append("unknown_sender")

        is_scam = scam_score >= 0.5
        is_spam = spam_score >= 0.4

        return SafetyResult(
            is_scam=is_scam,
            is_spam=is_spam,
            scam_score=min(1.0, scam_score),
            spam_score=min(1.0, spam_score),
            reasons=reasons,
            has_direct_mention=has_direct_mention,
            has_otp_reminder=has_otp_reminder,
            has_payment_reminder=has_payment_reminder,
            has_family_emergency=has_family_emergency,
            media_confidence=media_confidence,
        )

    def _check_direct_mention(self, text: str, user_id: str) -> bool:
        """Check if user is directly mentioned or addressed."""
        mention_patterns = ["@", "you", "your", "tumhara", "aapka", "tera"]
        return any(p in text for p in mention_patterns)

    def _check_otp_reminder(self, text: str, context: MessageContext) -> bool:
        """Check if this is a legitimate OTP reminder from trusted source."""
        if not context.sender_context.is_business:
            return False
        if not context.sender_context.is_verified_business:
            return False
        otp_keywords = ["otp", "verification code", "one time password"]
        return any(kw in text for kw in otp_keywords)

    def _check_payment_reminder(self, text: str, context: MessageContext) -> bool:
        """Check if this is a legitimate payment reminder."""
        if not context.sender_context.is_business:
            return False
        rel = context.sender_context.relationship_with_user
        if rel is None:
            return False
        payment_keywords = ["payment due", "bill", "invoice", "amount", "pay by"]
        return any(kw in text for kw in payment_keywords)

    def _check_family_emergency(self, text: str) -> bool:
        """Check for family emergency signals."""
        emergency_keywords = [
            "emergency", "hospital", "accident", "urgent help",
            "call me now", "please call", "something happened",
            "mom", "dad", "papa", "mummy", "bhai", "didi",
        ]
        return any(kw in text for kw in emergency_keywords)
