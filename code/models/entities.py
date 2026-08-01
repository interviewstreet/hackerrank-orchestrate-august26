"""
Entity Data Models

Pydantic models for all entities in the Message Notification Router.
These models provide validation, serialization, and type safety.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# =============================================================================
# Enums
# =============================================================================


class ConversationType(str, Enum):
    """Type of conversation."""

    PERSONAL = "personal"
    GROUP = "group"
    BUSINESS = "business"


class MediaType(str, Enum):
    """Type of media attachment."""

    IMAGE = "image"
    VOICE = "voice"
    NONE = ""


class GroupType(str, Enum):
    """Type of group."""

    FAMILY = "family"
    EXTENDED_FAMILY = "extended_family"
    SOCIETY = "society"
    SCHOOL_GROUP = "school_group"
    COWORKER = "coworker"
    MARKETPLACE = "marketplace"
    FRIENDS = "friends"
    ALUMNI = "alumni"
    HOBBY = "hobby"
    NEIGHBORHOOD = "neighborhood"
    RELIGIOUS = "religious"


class MemberRole(str, Enum):
    """Role of a member in a group."""

    ADMIN = "admin"
    MEMBER = "member"


class BusinessCategory(str, Enum):
    """Category of business account."""

    BANKING = "banking"
    E_COMMERCE = "e-commerce"
    FOOD_DELIVERY = "food_delivery"
    TELECOM = "telecom"
    PHARMACY = "pharmacy"
    SALON = "salon"
    HOSPITAL = "hospital"
    INSURANCE = "insurance"
    SCHOOL = "school"
    GYM = "gym"
    CHARITY = "charity"
    TRAVEL = "travel"
    STREAMING = "streaming"
    GROCERY = "grocery"
    UTILITY = "utility"
    AUTOMOTIVE = "automotive"
    REAL_ESTATE = "real_estate"
    RECRUITMENT = "recruitment"
    FINANCE = "finance"
    HEALTHCARE = "healthcare"
    UNKNOWN = "unknown"


class RoutingAction(str, Enum):
    """Routing decision action."""

    NOTIFY = "notify"
    DIGEST = "digest"
    MUTE = "mute"


class MessageTypeCategory(str, Enum):
    """Category of message content."""

    PERSONAL = "personal"
    URGENT = "urgent"
    EVENT = "event"
    PAYMENT = "payment"
    BUSINESS_UPDATE = "business_update"
    PROMOTION = "promotion"
    GREETING = "greeting"
    FORWARD = "forward"
    SPAM = "spam"
    SCAM = "scam"
    UNKNOWN = "unknown"


class UserBusinessRelationship(str, Enum):
    """How user knows a business."""

    PURCHASE = "purchase"
    SUBSCRIPTION = "subscription"
    INQUIRY = "inquiry"
    APPOINTMENT = "appointment"
    ACCOUNT_HOLDER = "account_holder"
    MEMBERSHIP = "membership"
    REGISTERED_USER = "registered_user"


# =============================================================================
# Core Entity Models
# =============================================================================


class User(BaseModel):
    """User entity with notification preferences."""

    user_id: str = Field(..., description="Unique user identifier")
    do_not_disturb_window: Optional[str] = Field(
        None, description="DND window in format 'HH:MM-HH:MM'"
    )
    messages_opened_30d: int = Field(
        0, ge=0, description="Messages opened in last 30 days"
    )
    messages_replied_30d: int = Field(
        0, ge=0, description="Messages replied to in last 30 days"
    )
    notifications_dismissed_30d: int = Field(
        0, ge=0, description="Notifications dismissed in last 30 days"
    )
    messages_reported_30d: int = Field(
        0, ge=0, description="Messages reported in last 30 days"
    )

    @property
    def engagement_score(self) -> float:
        """Calculate user engagement score (0-1)."""
        total_actions = (
            self.messages_opened_30d
            + self.messages_replied_30d
            + self.notifications_dismissed_30d
        )
        if total_actions == 0:
            return 0.5  # Neutral for users with no history

        positive_actions = self.messages_opened_30d + self.messages_replied_30d
        return positive_actions / total_actions

    @property
    def is_high_reporter(self) -> bool:
        """Check if user reports many messages."""
        return self.messages_reported_30d > 5


class Group(BaseModel):
    """Group entity."""

    group_id: str = Field(..., description="Unique group identifier")
    group_name: str = Field(..., description="Display name of the group")
    group_type: str = Field(..., description="Type of group")
    member_count: int = Field(..., ge=1, description="Number of members")
    admin_count: int = Field(..., ge=1, description="Number of admins")
    created_at: datetime = Field(..., description="Group creation timestamp")
    messages_30d: int = Field(0, ge=0, description="Messages in last 30 days")

    @property
    def is_active(self) -> bool:
        """Check if group is active (>10 messages/month)."""
        return self.messages_30d > 10

    @property
    def is_large(self) -> bool:
        """Check if group is large (>50 members)."""
        return self.member_count > 50


class GroupMember(BaseModel):
    """Group membership entity."""

    group_id: str = Field(..., description="Group identifier")
    user_id: str = Field(..., description="User identifier")
    role: MemberRole = Field(..., description="Role in the group")
    joined_at: datetime = Field(..., description="Join timestamp")
    messages_sent_30d: int = Field(0, ge=0, description="Messages sent in 30 days")
    messages_read_30d: int = Field(0, ge=0, description="Messages read in 30 days")
    replies_sent_30d: int = Field(0, ge=0, description="Replies sent in 30 days")
    notifications_dismissed_30d: int = Field(
        0, ge=0, description="Notifications dismissed"
    )
    group_muted_by_user: bool = Field(False, description="User has muted this group")

    @property
    def is_admin(self) -> bool:
        """Check if member is an admin."""
        return self.role == MemberRole.ADMIN

    @property
    def is_active_member(self) -> bool:
        """Check if member is active in the group."""
        return self.messages_sent_30d > 0 or self.replies_sent_30d > 0


class BusinessAccount(BaseModel):
    """Business account entity."""

    business_id: str = Field(..., description="Unique business identifier")
    display_name: str = Field(..., description="Display name")
    brand_name: str = Field(..., description="Brand name")
    category: str = Field(..., description="Business category")
    verified: bool = Field(False, description="Is officially verified")
    official_domain: Optional[str] = Field(None, description="Official website domain")
    domain_used_by_sender: Optional[str] = Field(
        None, description="Domain used in messages"
    )
    account_age_days: int = Field(..., ge=0, description="Account age in days")
    messages_sent_30d: int = Field(0, ge=0, description="Messages sent in 30 days")
    user_reports_30d: int = Field(0, ge=0, description="User reports in 30 days")
    domain_used_by_sender_age_days: Optional[int] = Field(
        None, ge=0, description="Age of domain used"
    )

    @property
    def has_domain_mismatch(self) -> bool:
        """Check if there's a domain mismatch (potential scam indicator)."""
        if not self.official_domain or not self.domain_used_by_sender:
            return False
        # Normalize domains for comparison
        official = self.official_domain.lower().replace("www.", "")
        used = self.domain_used_by_sender.lower().replace("www.", "")
        return official != used

    @property
    def is_suspicious(self) -> bool:
        """Check if business account has suspicious indicators."""
        if not self.verified and self.has_domain_mismatch:
            return True
        if self.user_reports_30d > 20:
            return True
        if (
            self.domain_used_by_sender_age_days is not None
            and self.domain_used_by_sender_age_days < 30
        ):
            return True
        return False

    @property
    def trust_score(self) -> float:
        """Calculate trust score (0-1)."""
        score = 0.5  # Start neutral

        if self.verified:
            score += 0.3
        else:
            score -= 0.2

        if self.has_domain_mismatch:
            score -= 0.3

        if self.user_reports_30d > 20:
            score -= 0.3
        elif self.user_reports_30d > 5:
            score -= 0.1

        if self.account_age_days > 365:
            score += 0.1
        elif self.account_age_days < 30:
            score -= 0.1

        return max(0.0, min(1.0, score))


class UserBusinessHistory(BaseModel):
    """User-business relationship history."""

    user_id: str = Field(..., description="User identifier")
    business_id: str = Field(..., description="Business identifier")
    why_user_knows_account: str = Field(..., description="Relationship type")
    last_activity_at: datetime = Field(..., description="Last activity timestamp")
    allows_promotions: bool = Field(True, description="User allows promotions")
    promotions_opted_out_at: Optional[datetime] = Field(
        None, description="Opt-out timestamp"
    )
    activity_count_180d: int = Field(0, ge=0, description="Activities in 180 days")
    messages_opened_30d: int = Field(0, ge=0, description="Messages opened in 30 days")
    messages_dismissed_30d: int = Field(
        0, ge=0, description="Messages dismissed in 30 days"
    )
    messages_replied_30d: int = Field(
        0, ge=0, description="Messages replied in 30 days"
    )
    last_reply_at: Optional[datetime] = Field(None, description="Last reply timestamp")

    @property
    def is_active_relationship(self) -> bool:
        """Check if user has active relationship with business."""
        return self.activity_count_180d > 0

    @property
    def has_opted_out(self) -> bool:
        """Check if user has opted out of promotions."""
        return self.promotions_opted_out_at is not None or not self.allows_promotions


class Message(BaseModel):
    """Message entity (both current and historical)."""

    message_id: str = Field(..., description="Unique message identifier")
    user_id: str = Field(..., description="Receiving user ID")
    conversation_type: ConversationType = Field(..., description="Type of conversation")
    group_id: Optional[str] = Field(None, description="Group ID if group message")
    business_id: Optional[str] = Field(
        None, description="Business ID if business message"
    )
    sender_user_id: Optional[str] = Field(
        None, description="Sender user ID for personal/group"
    )
    created_at: datetime = Field(..., description="Message timestamp")
    message_text: Optional[str] = Field(None, description="Text content")
    media_type: Optional[str] = Field(None, description="Type of media attachment")
    media_id: Optional[str] = Field(None, description="Media attachment ID")
    forwarded_count: int = Field(0, ge=0, description="Forward count")

    @field_validator("media_type", mode="before")
    @classmethod
    def normalize_media_type(cls, v: str | None) -> str | None:
        """Normalize empty strings to None."""
        if v == "" or v is None:
            return None
        return v

    @property
    def has_media(self) -> bool:
        """Check if message has media attachment."""
        return self.media_type is not None and self.media_type != ""

    @property
    def is_image(self) -> bool:
        """Check if message has image attachment."""
        return self.media_type == "image"

    @property
    def is_voice_note(self) -> bool:
        """Check if message has voice note attachment."""
        return self.media_type == "voice"

    @property
    def is_forwarded(self) -> bool:
        """Check if message is forwarded."""
        return self.forwarded_count > 0

    @property
    def is_heavily_forwarded(self) -> bool:
        """Check if message is heavily forwarded (potential chain message)."""
        return self.forwarded_count >= 5


class MessageEvent(BaseModel):
    """User interaction event with a message."""

    user_id: str = Field(..., description="User identifier")
    message_id: str = Field(..., description="Message identifier")
    message_opened: bool = Field(False, description="User opened the message")
    message_replied: bool = Field(False, description="User replied to the message")
    reaction_time_minutes: Optional[int] = Field(
        None, ge=0, description="Time to react in minutes"
    )
    notification_dismissed: bool = Field(False, description="User dismissed notification")
    muted_after_message: bool = Field(False, description="User muted after this message")
    message_reported: bool = Field(False, description="User reported the message")

    @property
    def was_engaged(self) -> bool:
        """Check if user engaged with the message."""
        return self.message_opened or self.message_replied

    @property
    def was_quick_response(self) -> bool:
        """Check if user responded quickly (<5 minutes)."""
        return self.reaction_time_minutes is not None and self.reaction_time_minutes < 5


class DailyNotificationSummary(BaseModel):
    """Daily notification statistics for a user."""

    user_id: str = Field(..., description="User identifier")
    date: datetime = Field(..., description="Date of summary")
    notifications_sent: int = Field(0, ge=0, description="Notifications sent")
    notifications_dismissed: int = Field(0, ge=0, description="Notifications dismissed")

    @property
    def dismissal_rate(self) -> float:
        """Calculate dismissal rate for the day."""
        if self.notifications_sent == 0:
            return 0.0
        return self.notifications_dismissed / self.notifications_sent


class ImageMetadata(BaseModel):
    """Image file metadata."""

    image_id: str = Field(..., description="Image identifier")
    file_path: str = Field(..., description="Relative file path")


class VoiceNoteMetadata(BaseModel):
    """Voice note file metadata."""

    voice_note_id: str = Field(..., description="Voice note identifier")
    file_path: str = Field(..., description="Relative file path")


# =============================================================================
# Output Models
# =============================================================================


class RoutingDecision(BaseModel):
    """Routing decision output for a message."""

    message_id: str = Field(..., description="Message identifier")
    action: RoutingAction = Field(..., description="Routing action")
    message_type: MessageTypeCategory = Field(..., description="Message category")
    reason: str = Field(..., description="Human-readable explanation")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    evidence_message_ids: str = Field(
        "none", description="Semicolon-separated evidence IDs or 'none'"
    )

    def to_csv_row(self) -> dict[str, str]:
        """Convert to CSV row format."""
        return {
            "message_id": self.message_id,
            "action": self.action.value,
            "message_type": self.message_type.value,
            "reason": self.reason,
            "confidence": str(self.confidence),
            "evidence_message_ids": self.evidence_message_ids,
        }


class SampleMessage(BaseModel):
    """Sample message with ground truth for validation."""

    message_id: str = Field(..., description="Message identifier")
    action: Optional[RoutingAction] = Field(None, description="Expected action")
    message_type: Optional[MessageTypeCategory] = Field(
        None, description="Expected message type"
    )
    reason: Optional[str] = Field(None, description="Expected reason")
    confidence: Optional[float] = Field(None, description="Expected confidence")
    evidence_message_ids: Optional[str] = Field(None, description="Expected evidence")
