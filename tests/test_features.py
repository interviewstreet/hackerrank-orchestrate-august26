import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.context import DatasetContext
from notification_router.features import extract_context_features


def _empty_context(**overrides) -> DatasetContext:
    values = {
        "users": pd.DataFrame(columns=["user_id", "notifications_dismissed_30d"]),
        "groups": pd.DataFrame(columns=["group_id", "group_type"]),
        "group_members": pd.DataFrame(
            columns=[
                "group_id",
                "user_id",
                "role",
                "replies_sent_30d",
                "notifications_dismissed_30d",
                "group_muted_by_user",
            ]
        ),
        "business_accounts": pd.DataFrame(
            columns=[
                "business_id",
                "verified",
                "official_domain",
                "domain_used_by_sender",
                "account_age_days",
                "user_reports_30d",
            ]
        ),
        "user_business_history": pd.DataFrame(
            columns=[
                "user_id",
                "business_id",
                "allows_promotions",
                "activity_count_180d",
                "messages_opened_30d",
                "messages_dismissed_30d",
                "messages_replied_30d",
            ]
        ),
        "message_history": pd.DataFrame(
            columns=[
                "message_id",
                "user_id",
                "created_at",
                "conversation_type",
                "group_id",
                "business_id",
                "sender_user_id",
                "message_text",
            ]
        ),
        "message_events": pd.DataFrame(
            columns=[
                "user_id",
                "message_id",
                "message_opened",
                "message_replied",
                "notification_dismissed",
                "muted_after_message",
                "message_reported",
            ]
        ),
        "daily_notification_summary": pd.DataFrame(
            columns=[
                "user_id",
                "date",
                "notifications_sent",
                "notifications_dismissed",
            ]
        ),
    }
    values.update(overrides)
    return DatasetContext(**values)


def test_group_roles_mute_state_and_fatigue_affect_features():
    context = _empty_context(
        users=pd.DataFrame(
            [{"user_id": "u1", "notifications_dismissed_30d": 20}]
        ),
        groups=pd.DataFrame([{"group_id": "g1", "group_type": "society"}]),
        group_members=pd.DataFrame(
            [
                {
                    "group_id": "g1",
                    "user_id": "u1",
                    "role": "member",
                    "replies_sent_30d": 0,
                    "notifications_dismissed_30d": 12,
                    "group_muted_by_user": 1,
                },
                {
                    "group_id": "g1",
                    "user_id": "admin",
                    "role": "admin",
                    "replies_sent_30d": 4,
                    "notifications_dismissed_30d": 0,
                    "group_muted_by_user": 0,
                },
            ]
        ),
        daily_notification_summary=pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "date": "2026-07-09",
                    "notifications_sent": 25,
                    "notifications_dismissed": 20,
                }
            ]
        ),
    )
    message = {
        "user_id": "u1",
        "sender_user_id": "admin",
        "conversation_type": "group",
        "group_id": "g1",
        "created_at": "2026-07-10 12:00",
        "forwarded_count": 0,
    }

    features = extract_context_features(message, context)

    assert features.urgency_adjustment == 0.2
    assert features.usefulness_adjustment < 0


def test_business_relationship_and_trust_raise_usefulness():
    context = _empty_context(
        business_accounts=pd.DataFrame(
            [
                {
                    "business_id": "b1",
                    "verified": 1,
                    "official_domain": "brand.example",
                    "domain_used_by_sender": "brand.example",
                    "account_age_days": 400,
                    "user_reports_30d": 0,
                }
            ]
        ),
        user_business_history=pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "business_id": "b1",
                    "allows_promotions": 1,
                    "activity_count_180d": 3,
                    "messages_opened_30d": 5,
                    "messages_dismissed_30d": 1,
                    "messages_replied_30d": 1,
                }
            ]
        ),
    )
    message = {
        "user_id": "u1",
        "conversation_type": "business",
        "business_id": "b1",
        "created_at": "2026-07-10 12:00",
        "forwarded_count": 0,
    }

    features = extract_context_features(message, context)

    assert features.usefulness_adjustment >= 0.4
    assert features.risk_adjustment == 0
    assert features.promotions_allowed is True


def test_domain_mismatch_reports_and_repeated_forwards_raise_risk():
    context = _empty_context(
        business_accounts=pd.DataFrame(
            [
                {
                    "business_id": "b1",
                    "verified": 0,
                    "official_domain": "brand.example",
                    "domain_used_by_sender": "lookalike.example",
                    "account_age_days": 2,
                    "user_reports_30d": 3,
                }
            ]
        )
    )
    message = {
        "user_id": "u1",
        "conversation_type": "business",
        "business_id": "b1",
        "created_at": "2026-07-10 12:00",
        "forwarded_count": 5,
    }

    features = extract_context_features(message, context)

    assert features.risk_adjustment >= 0.8
    assert features.forwarded_count == 5


def test_source_history_exposes_negative_engagement_tendency():
    history = pd.DataFrame(
        [
            {
                "message_id": "h1",
                "user_id": "u1",
                "created_at": "2026-07-01",
                "conversation_type": "group",
                "group_id": "g1",
                "business_id": None,
                "sender_user_id": "s1",
                "message_text": "Old chatter one",
            },
            {
                "message_id": "h2",
                "user_id": "u1",
                "created_at": "2026-07-02",
                "conversation_type": "group",
                "group_id": "g1",
                "business_id": None,
                "sender_user_id": "s2",
                "message_text": "Old chatter two",
            },
        ]
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "message_id": message_id,
                "message_opened": 0,
                "message_replied": 0,
                "notification_dismissed": 1,
                "muted_after_message": 0,
                "message_reported": 0,
            }
            for message_id in ("h1", "h2")
        ]
    )
    context = _empty_context(
        message_history=history,
        message_events=events,
        groups=pd.DataFrame(
            [{"group_id": "g1", "group_type": "family"}]
        ),
    )

    features = extract_context_features(
        {
            "user_id": "u1",
            "conversation_type": "group",
            "group_id": "g1",
            "sender_user_id": "s3",
            "created_at": "2026-07-10",
            "message_text": "A new unrelated topic",
            "forwarded_count": 0,
        },
        context,
    )

    assert features.source_affinity < 0
    assert features.source_negative_rate == 1.0
