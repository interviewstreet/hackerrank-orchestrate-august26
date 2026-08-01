"""Group, business, relationship, and sender-trust features."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from notification_router.data.indexes import MessageContext
from notification_router.features.temporal import is_in_quiet_hours
from notification_router.features.text import normalize_text


@dataclass(frozen=True, slots=True)
class MetadataFeatures:
    """Normalized trust, relationship, interruption, and fatigue signals."""

    direct_mention: bool
    action_request: bool
    urgent_language: bool
    negative_urgency: bool
    quiet_hours: bool
    group_muted: bool
    sender_is_admin: bool
    business_verified: bool
    business_relationship: bool
    promotions_allowed: bool | None
    promotions_opted_out: bool
    business_reports_30d: int
    recent_notifications: int
    recent_dismissal_rate: float


URGENT_PATTERN = re.compile(
    r"\b(urgent|emergency|immediately|right now|now|eod|today|deadline|"
    r"cannot wait|can't wait|max|blocked|expire|crossed (?:the )?alert threshold|"
    r"within \d+ (?:min|mins|minutes|hour|hours)|in (?:the )?next \d+ (?:min|mins|minutes)|"
    r"in \d+ hours?|\d+ min(?:ute)?s? me|jaldi|abhi|warna|band hone wala|"
    r"avant \d{1,2}h)\b"
)
ACTION_PATTERN = re.compile(
    r"\b(can you|could you|please|pls|reply|call|join|send|confirm|fill|check|bring|"
    r"submit|pick up|le aao|hata do|merci de venir|recuperer|récupérer)\b"
)
NEGATIVE_URGENCY_PATTERN = re.compile(
    r"\b(nothing urgent|nothing dramatic|no rush|whenever (?:you are|you're) free|"
    r"tomorrow when (?:you are|you're) free|don't call now|koi urgency nahi|"
    r"urgency nahi)\b"
)


def _daily_load(context: MessageContext) -> tuple[int, float]:
    message_date = context.message["created_at"].normalize()
    eligible = [
        record
        for record in context.daily_notifications
        if record["date"] <= message_date
    ][:7]
    sent = sum(int(record["notifications_sent"]) for record in eligible)
    dismissed = sum(int(record["notifications_dismissed"]) for record in eligible)
    return sent, dismissed / sent if sent else 0.0


def extract_metadata_features(context: MessageContext, text: str) -> MetadataFeatures:
    """Extract deterministic context signals without reading expected labels."""
    normalized = normalize_text(text)
    user_id = str(context.message["user_id"])
    direct_mention = bool(re.search(rf"(?<!\w)@{re.escape(user_id)}(?!\w)", normalized))
    negative_urgency = bool(NEGATIVE_URGENCY_PATTERN.search(normalized))
    urgent_language = bool(URGENT_PATTERN.search(normalized)) and not negative_urgency
    action_request = bool(ACTION_PATTERN.search(normalized))

    group_muted = bool(
        context.receiver_membership and context.receiver_membership["group_muted_by_user"]
    )
    sender_is_admin = bool(
        context.sender_membership and context.sender_membership["role"] == "admin"
    )
    business_verified = bool(context.business and context.business["verified"])
    business_reports = int(context.business["user_reports_30d"]) if context.business else 0

    relationship = context.business_history
    business_relationship = False
    promotions_allowed: bool | None = None
    promotions_opted_out = False
    if relationship:
        age = context.message["created_at"] - relationship["last_activity_at"]
        business_relationship = age <= pd.Timedelta(days=180)
        promotions_allowed = bool(relationship["allows_promotions"])
        promotions_opted_out = not pd.isna(relationship["promotions_opted_out_at"])

    recent_notifications, recent_dismissal_rate = _daily_load(context)
    return MetadataFeatures(
        direct_mention=direct_mention,
        action_request=action_request,
        urgent_language=urgent_language,
        negative_urgency=negative_urgency,
        quiet_hours=is_in_quiet_hours(
            context.message["created_at"], str(context.user["do_not_disturb_window"])
        ),
        group_muted=group_muted,
        sender_is_admin=sender_is_admin,
        business_verified=business_verified,
        business_relationship=business_relationship,
        promotions_allowed=promotions_allowed,
        promotions_opted_out=promotions_opted_out,
        business_reports_30d=business_reports,
        recent_notifications=recent_notifications,
        recent_dismissal_rate=recent_dismissal_rate,
    )
