import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.classifier import classify_message
from notification_router.confidence import ActionScores, calibrate_confidence
from notification_router.context import DatasetContext
from notification_router.features import extract_context_features
from notification_router.retrieval import retrieve_evidence
from notification_router.semantic import semantic_similarity


def _build_context() -> DatasetContext:
    users = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "do_not_disturb_window": "23:00-08:00",
                "messages_opened_30d": 40,
                "messages_replied_30d": 8,
                "notifications_dismissed_30d": 20,
                "messages_reported_30d": 1,
            }
        ]
    )
    groups = pd.DataFrame(
        [{"group_id": "g1", "group_name": "Test Group", "group_type": "society", "member_count": 50, "admin_count": 2, "created_at": "2026-01-01", "messages_30d": 300}]
    )
    group_members = pd.DataFrame(
        [
            {
                "group_id": "g1",
                "user_id": "u1",
                "role": "member",
                "joined_at": "2026-01-01",
                "messages_sent_30d": 1,
                "messages_read_30d": 20,
                "replies_sent_30d": 0,
                "notifications_dismissed_30d": 15,
                "group_muted_by_user": 1,
            },
            {
                "group_id": "g1",
                "user_id": "admin1",
                "role": "admin",
                "joined_at": "2026-01-01",
                "messages_sent_30d": 10,
                "messages_read_30d": 50,
                "replies_sent_30d": 4,
                "notifications_dismissed_30d": 0,
                "group_muted_by_user": 0,
            },
        ]
    )
    business_accounts = pd.DataFrame(
        [
            {
                "business_id": "b1",
                "display_name": "Test Brand",
                "brand_name": "Test Brand",
                "category": "retail",
                "verified": 1,
                "official_domain": "brand.example",
                "domain_used_by_sender": "brand.example",
                "account_age_days": 400,
                "messages_sent_30d": 20,
                "user_reports_30d": 0,
                "domain_used_by_sender_age_days": 400,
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
                "activity_count_180d": 3,
                "messages_opened_30d": 3,
                "messages_dismissed_30d": 1,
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
                "created_at": "2026-07-09 09:00:00",
                "message_text": "Delivery notice for your recent order.",
                "media_type": None,
                "media_id": None,
                "forwarded_count": 0,
            },
            {
                "message_id": "hist_2",
                "user_id": "u1",
                "conversation_type": "group",
                "group_id": "g1",
                "business_id": None,
                "sender_user_id": "admin1",
                "created_at": "2026-07-08 11:00:00",
                "message_text": "Society notice: water supply will be interrupted today.",
                "media_type": None,
                "media_id": None,
                "forwarded_count": 0,
            },
        ]
    )
    message_events = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "message_id": "hist_1",
                "message_opened": 1,
                "message_replied": 1,
                "reaction_time_minutes": 3.0,
                "notification_dismissed": 0,
                "muted_after_message": 0,
                "message_reported": 0,
            },
            {
                "user_id": "u1",
                "message_id": "hist_2",
                "message_opened": 1,
                "message_replied": 0,
                "reaction_time_minutes": 10.0,
                "notification_dismissed": 0,
                "muted_after_message": 0,
                "message_reported": 0,
            },
        ]
    )
    daily_notification_summary = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "date": "2026-07-09",
                "notifications_sent": 25,
                "notifications_dismissed": 20,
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


def test_smoke_all_feature_modules():
    context = _build_context()

    message = {
        "message_id": "smoke_001",
        "user_id": "u1",
        "conversation_type": "group",
        "group_id": "g1",
        "sender_user_id": "admin1",
        "created_at": "2026-07-10 12:00",
        "message_text": "Society notice: water supply will be interrupted today.",
        "media_type": None,
        "media_id": None,
        "forwarded_count": 0,
    }

    features = extract_context_features(message, context)
    evidence = retrieve_evidence(message, context.message_history, context.message_events)
    similarity = semantic_similarity("Shipment update", "Delivery notice")
    scores = ActionScores(notify=0.6, digest=0.5, mute=0.2)
    confidence = calibrate_confidence(
        action="notify",
        scores=scores,
        evidence_strength=0.8,
        context_coverage=1.0,
        has_content=True,
        urgency=0.4,
        risk=0.1,
    )
    result = classify_message(message, context)

    assert features.urgency_adjustment > 0
    assert features.usefulness_adjustment <= 0.2
    assert features.risk_adjustment >= 0
    assert evidence.message_ids
    assert similarity.combined > 0.4
    assert confidence.value >= 0.7
    assert result["action"] in {"notify", "digest", "mute"}
    assert result["evidence_message_ids"] == "none"


def test_smoke_business_context_and_promotions():
    context = _build_context()
    message = {
        "message_id": "smoke_002",
        "user_id": "u1",
        "conversation_type": "business",
        "business_id": "b1",
        "created_at": "2026-07-10 12:00",
        "message_text": "Limited time offer just for you.",
        "media_type": None,
        "media_id": None,
        "forwarded_count": 0,
    }

    features = extract_context_features(message, context)
    result = classify_message(message, context)

    assert features.usefulness_adjustment >= 0.2
    assert result["action"] in {"digest", "mute"}
    assert result["message_type"] in {"promotion", "business_update", "unknown"}


def test_smoke_missing_media_caps_confidence():
    context = _build_context()
    message = {
        "message_id": "smoke_003",
        "user_id": "u1",
        "conversation_type": "personal",
        "sender_user_id": "u2",
        "created_at": "2026-07-10 12:00",
        "message_text": "",
        "media_type": "voice",
        "media_id": "vn_001",
        "forwarded_count": 0,
    }

    result = classify_message(message, context)

    assert result["confidence"] <= 0.6
