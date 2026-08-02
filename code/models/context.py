"""
Context Models

Aggregated context models used for routing decisions.
These models combine multiple entity data sources into
unified context objects for the decision engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

from code.models.entities import (
    BusinessAccount,
    DailyNotificationSummary,
    Group,
    GroupMember,
    Message,
    MessageEvent,
    User,
    UserBusinessHistory,
)


class UserContext(BaseModel):
    """Aggregated user context for routing decisions."""

    user: User = Field(..., description="User entity")
    group_memberships: list[GroupMember] = Field(
        default_factory=list, description="User's group memberships"
    )
    business_relationships: list[UserBusinessHistory] = Field(
        default_factory=list, description="User's business relationships"
    )
    recent_notifications: list[DailyNotificationSummary] = Field(
        default_factory=list, description="Recent notification stats"
    )
    message_history: list[Message] = Field(
        default_factory=list, description="Recent messages received"
    )
    message_events: list[MessageEvent] = Field(
        default_factory=list, description="User's message interactions"
    )

    @property
    def is_overwhelmed(self) -> bool:
        """Check if user is receiving too many notifications."""
        if not self.recent_notifications:
            return False
        recent = self.recent_notifications[-7:]  # Last 7 days
        avg_daily = sum(n.notifications_sent for n in recent) / len(recent)
        return avg_daily > 15

    @property
    def average_dismissal_rate(self) -> float:
        """Calculate average dismissal rate over recent period."""
        if not self.recent_notifications:
            return 0.0
        rates = [n.dismissal_rate for n in self.recent_notifications]
        return sum(rates) / len(rates) if rates else 0.0

    @property
    def muted_group_ids(self) -> set[str]:
        """Get IDs of groups muted by user."""
        return {
            gm.group_id for gm in self.group_memberships if gm.group_muted_by_user
        }

    @property
    def admin_group_ids(self) -> set[str]:
        """Get IDs of groups where user is admin."""
        return {gm.group_id for gm in self.group_memberships if gm.is_admin}

    def get_group_membership(self, group_id: str) -> Optional[GroupMember]:
        """Get membership for a specific group."""
        for gm in self.group_memberships:
            if gm.group_id == group_id:
                return gm
        return None

    def get_business_relationship(
        self, business_id: str
    ) -> Optional[UserBusinessHistory]:
        """Get relationship with a specific business."""
        for br in self.business_relationships:
            if br.business_id == business_id:
                return br
        return None

    def has_opted_out_of_business(self, business_id: str) -> bool:
        """Check if user has opted out of business communications."""
        rel = self.get_business_relationship(business_id)
        return rel is not None and rel.has_opted_out


class SenderContext(BaseModel):
    """Context about the message sender."""

    sender_user_id: Optional[str] = Field(None, description="Sender user ID")
    sender_user: Optional[User] = Field(None, description="Sender user entity")
    is_business: bool = Field(False, description="Is business sender")
    business_account: Optional[BusinessAccount] = Field(
        None, description="Business account if business sender"
    )
    relationship_with_user: Optional[UserBusinessHistory] = Field(
        None, description="User's relationship with business"
    )
    messages_to_user_30d: int = Field(
        0, description="Messages sent to this user in 30 days"
    )

    @property
    def is_verified_business(self) -> bool:
        """Check if sender is a verified business."""
        return self.is_business and self.business_account is not None and self.business_account.verified

    @property
    def trust_score(self) -> float:
        """Calculate sender trust score."""
        if self.is_business and self.business_account:
            return self.business_account.trust_score
        # Personal senders get neutral trust by default
        return 0.5


class GroupContext(BaseModel):
    """Context about the group for group messages."""

    group: Optional[Group] = Field(None, description="Group entity")
    user_membership: Optional[GroupMember] = Field(
        None, description="User's membership in group"
    )
    sender_membership: Optional[GroupMember] = Field(
        None, description="Sender's membership in group"
    )
    total_members: int = Field(0, description="Total group members")
    active_members_30d: int = Field(0, description="Active members in 30 days")

    @property
    def is_muted_by_user(self) -> bool:
        """Check if group is muted by user."""
        return (
            self.user_membership is not None
            and self.user_membership.group_muted_by_user
        )

    @property
    def is_sender_admin(self) -> bool:
        """Check if sender is group admin."""
        return (
            self.sender_membership is not None and self.sender_membership.is_admin
        )

    @property
    def is_user_admin(self) -> bool:
        """Check if receiving user is group admin."""
        return self.user_membership is not None and self.user_membership.is_admin


class MessageContext(BaseModel):
    """Complete context for a message routing decision."""

    message: Message = Field(..., description="Message to route")
    user_context: UserContext = Field(..., description="Receiving user context")
    sender_context: SenderContext = Field(..., description="Sender context")
    group_context: Optional[GroupContext] = Field(
        None, description="Group context if group message"
    )
    similar_historical_messages: list[Message] = Field(
        default_factory=list, description="Similar past messages"
    )
    similar_message_events: list[MessageEvent] = Field(
        default_factory=list, description="User reactions to similar messages"
    )
    extracted_text: Optional[str] = Field(
        None, description="Text extracted from media (OCR/ASR)"
    )
    features: Optional["ContextFeatures"] = Field(
        None, description="Extracted context features"
    )
    timestamp: datetime = Field(
        default_factory=datetime.now, description="Context creation time"
    )

    @property
    def full_text_content(self) -> str:
        """Get full text content including extracted media text."""
        parts = []
        if self.message.message_text:
            parts.append(self.message.message_text)
        if self.extracted_text:
            parts.append(f"[Media content: {self.extracted_text}]")
        return " ".join(parts) if parts else ""

    @property
    def is_from_muted_group(self) -> bool:
        """Check if message is from a muted group."""
        return (
            self.group_context is not None and self.group_context.is_muted_by_user
        )

    @property
    def is_from_opted_out_business(self) -> bool:
        """Check if message is from a business user opted out of."""
        if not self.message.business_id:
            return False
        return self.user_context.has_opted_out_of_business(self.message.business_id)


@dataclass
class RiskAssessment:
    """Risk assessment for a message."""

    score: float = 0.0
    factors: dict[str, float] = field(default_factory=dict)
    is_scam: bool = False
    is_spam: bool = False
    prompt_injection_detected: bool = False
    domain_mismatch: bool = False
    otp_request: bool = False
    payment_pressure: bool = False
    account_threat: bool = False

    def add_factor(self, name: str, weight: float) -> None:
        """Add a risk factor."""
        self.factors[name] = weight
        self.score = min(1.0, self.score + weight)

    @property
    def risk_level(self) -> str:
        """Get risk level category."""
        if self.score >= 0.7:
            return "high"
        elif self.score >= 0.5:
            return "medium"
        elif self.score >= 0.3:
            return "low"
        return "minimal"


class ContextFeatures(BaseModel):
    """Extracted features for context-based routing decisions."""

    # Relationship features
    relationship_strength: float = Field(
        0.0, ge=0.0, le=1.0, description="Strength of sender-user relationship"
    )
    interaction_frequency: float = Field(
        0.0, ge=0.0, description="Messages per day from sender"
    )
    last_interaction_days: Optional[float] = Field(
        None, description="Days since last interaction with sender"
    )
    reply_probability: float = Field(
        0.5, ge=0.0, le=1.0, description="Probability user will reply"
    )

    # Engagement features
    engagement_score: float = Field(
        0.0, ge=0.0, le=1.0, description="User engagement with sender"
    )
    business_affinity: float = Field(
        0.0, ge=0.0, le=1.0, description="User affinity for business sender"
    )

    # Importance features
    group_importance: float = Field(
        0.5, ge=0.0, le=1.0, description="Importance of group to user"
    )
    sender_importance: float = Field(
        0.5, ge=0.0, le=1.0, description="Importance of sender to user"
    )

    # History features
    urgency_history: float = Field(
        0.0, ge=0.0, le=1.0, description="Historical urgency from sender"
    )
    notification_load: float = Field(
        0.0, ge=0.0, description="Recent notification volume"
    )
    dismissal_rate: float = Field(
        0.0, ge=0.0, le=1.0, description="User's dismissal rate"
    )

    # Sender trust
    sender_trust_score: float = Field(
        0.5, ge=0.0, le=1.0, description="Trust score for sender"
    )

    # Computed scores
    notify_score: float = Field(
        0.0, ge=0.0, le=1.0, description="Score favoring notify action"
    )
    digest_score: float = Field(
        0.0, ge=0.0, le=1.0, description="Score favoring digest action"
    )
    mute_score: float = Field(
        0.0, ge=0.0, le=1.0, description="Score favoring mute action"
    )


@dataclass
class EvidenceResult:
    """Evidence retrieval result."""

    message_ids: list[str] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    events: list[MessageEvent] = field(default_factory=list)
    similarity_scores: dict[str, float] = field(default_factory=dict)

    def to_evidence_string(self) -> str:
        """Convert to evidence_message_ids format."""
        if not self.message_ids:
            return "none"
        return ";".join(self.message_ids)

    @property
    def has_evidence(self) -> bool:
        """Check if any evidence was found."""
        return len(self.message_ids) > 0

    @property
    def best_match_score(self) -> float:
        """Get highest similarity score."""
        if not self.similarity_scores:
            return 0.0
        return max(self.similarity_scores.values())
