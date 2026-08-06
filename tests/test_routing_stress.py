import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.classifier import classify_message
from notification_router.context import DatasetContext


def _build_context() -> DatasetContext:
    users = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "do_not_disturb_window": "23:00-08:00",
                "messages_opened_30d": 18,
                "messages_replied_30d": 4,
                "notifications_dismissed_30d": 8,
                "messages_reported_30d": 0,
            }
        ]
    )
    groups = pd.DataFrame(
        [
            {
                "group_id": "g1",
                "group_name": "Family",
                "group_type": "family",
                "member_count": 20,
                "admin_count": 1,
                "created_at": "2026-01-01",
                "messages_30d": 120,
            }
        ]
    )
    group_members = pd.DataFrame(
        [
            {
                "group_id": "g1",
                "user_id": "u1",
                "role": "member",
                "joined_at": "2026-01-01",
                "messages_sent_30d": 6,
                "messages_read_30d": 18,
                "replies_sent_30d": 1,
                "notifications_dismissed_30d": 4,
                "group_muted_by_user": 0,
            },
            {
                "group_id": "g1",
                "user_id": "admin1",
                "role": "admin",
                "joined_at": "2026-01-01",
                "messages_sent_30d": 20,
                "messages_read_30d": 50,
                "replies_sent_30d": 6,
                "notifications_dismissed_30d": 0,
                "group_muted_by_user": 0,
            },
        ]
    )
    business_accounts = pd.DataFrame(
        [
            {
                "business_id": "b1",
                "display_name": "Trusted Brand",
                "brand_name": "Trusted Brand",
                "category": "retail",
                "verified": 1,
                "official_domain": "brand.example",
                "domain_used_by_sender": "brand.example",
                "account_age_days": 600,
                "messages_sent_30d": 10,
                "user_reports_30d": 0,
                "domain_used_by_sender_age_days": 600,
            }
        ]
    )
    user_business_history = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "business_id": "b1",
                "why_user_knows_account": "recent_purchase",
                "last_activity_at": "2026-07-09 09:00:00",
                "allows_promotions": 1,
                "promotions_opted_out_at": None,
                "activity_count_180d": 4,
                "messages_opened_30d": 3,
                "messages_dismissed_30d": 0,
                "messages_replied_30d": 1,
                "last_reply_at": "2026-07-09 09:00:00",
            }
        ]
    )
    message_history = pd.DataFrame(
        [
            {
                "message_id": "hist_1",
                "user_id": "u1",
                "conversation_type": "business",
                "group_id": None,
                "business_id": "b1",
                "sender_user_id": None,
                "created_at": "2026-07-08 09:00:00",
                "message_text": "Your order is on the way.",
                "media_type": None,
                "media_id": None,
                "forwarded_count": 0,
            }
        ]
    )
    message_events = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "message_id": "hist_1",
                "message_opened": 1,
                "message_replied": 1,
                "reaction_time_minutes": 4.0,
                "notification_dismissed": 0,
                "muted_after_message": 0,
                "message_reported": 0,
            }
        ]
    )
    daily_notification_summary = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "date": "2026-07-09",
                "notifications_sent": 15,
                "notifications_dismissed": 6,
            }
        ]
    )
    return DatasetContext(
        users=users,
        groups=groups,
        group_members=group_members,
        business_accounts=business_accounts,
        user_business_history=user_business_history,
        message_history=message_history,
        message_events=message_events,
        daily_notification_summary=daily_notification_summary,
    )


@pytest.mark.parametrize(
    ("message", "expected_action", "expected_type"),
    [
        (
            {
                "message_id": "urgent_personal",
                "user_id": "u1",
                "conversation_type": "personal",
                "sender_user_id": "u2",
                "created_at": "2026-07-10 12:00",
                "message_text": "Can you call me now?",
                "media_type": None,
                "media_id": None,
                "forwarded_count": 0,
            },
            "notify",
            "urgent",
        ),
        (
            {
                "message_id": "greeting",
                "user_id": "u1",
                "conversation_type": "group",
                "group_id": "g1",
                "sender_user_id": "u2",
                "created_at": "2026-07-10 12:00",
                "message_text": "Good morning everyone, wishing you a peaceful day.",
                "media_type": None,
                "media_id": None,
                "forwarded_count": 0,
            },
            "digest",
            "greeting",
        ),
        (
            {
                "message_id": "promotion",
                "user_id": "u1",
                "conversation_type": "business",
                "business_id": "b1",
                "created_at": "2026-07-10 12:00",
                "message_text": "Limited time offer just for you.",
                "media_type": None,
                "media_id": None,
                "forwarded_count": 0,
            },
            "digest",
            "promotion",
        ),
        (
            {
                "message_id": "forward_spam",
                "user_id": "u1",
                "conversation_type": "group",
                "group_id": "g1",
                "sender_user_id": "u2",
                "created_at": "2026-07-10 12:00",
                "message_text": "Fwd as received: share this with everyone.",
                "media_type": None,
                "media_id": None,
                "forwarded_count": 7,
            },
            "mute",
            "spam",
        ),
    ],
)
def test_policy_matrix_covers_routing_paths(message, expected_action, expected_type):
    result = classify_message(message, _build_context())
    assert result["action"] == expected_action
    assert result["message_type"] == expected_type


def test_safety_advisory_mentions_otp_without_becoming_scam():
    result = classify_message(
        {
            "message_id": "safety_advisory",
            "user_id": "u1",
            "conversation_type": "business",
            "business_id": "b1",
            "created_at": "2026-07-10 12:00",
            "message_text": "Safety advisory: we will never ask for your OTP or password. Please do not share it.",
            "media_type": None,
            "media_id": None,
            "forwarded_count": 0,
        },
        _build_context(),
    )

    assert result["action"] == "digest"
    assert result["message_type"] != "scam"


def test_media_only_voice_note_keeps_confidence_conservative():
    result = classify_message(
        {
            "message_id": "voice_only",
            "user_id": "u1",
            "conversation_type": "personal",
            "sender_user_id": "u2",
            "created_at": "2026-07-10 12:00",
            "message_text": "",
            "media_type": "voice",
            "media_id": "vn_001",
            "forwarded_count": 0,
        },
        _build_context(),
    )

    assert result["confidence"] <= 0.6
    assert result["action"] in {"digest", "mute"}


def test_high_risk_payment_request_is_muted():
    result = classify_message(
        {
            "message_id": "payment_risk",
            "user_id": "u1",
            "conversation_type": "business",
            "business_id": "b1",
            "created_at": "2026-07-10 12:00",
            "message_text": "Verify your account and provide your payment card details.",
            "media_type": None,
            "media_id": None,
            "forwarded_count": 0,
        },
        _build_context(),
    )

    assert result["action"] == "mute"
    assert result["message_type"] == "scam"
