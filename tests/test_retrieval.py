import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.classifier import classify_message
from notification_router.context import DatasetContext
from notification_router.retrieval import retrieve_evidence


def _history(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["created_at"] = pd.to_datetime(frame["created_at"])
    return frame


def test_retrieval_uses_only_earlier_messages_from_same_source():
    incoming = {
        "message_id": "incoming",
        "user_id": "u1",
        "conversation_type": "group",
        "group_id": "g1",
        "created_at": "2026-07-10 12:00",
        "message_text": "Water supply update today",
    }
    history = _history(
        [
            {
                "message_id": "relevant",
                "user_id": "u1",
                "conversation_type": "group",
                "group_id": "g1",
                "created_at": "2026-07-09 12:00",
                "message_text": "Water supply update",
            },
            {
                "message_id": "future",
                "user_id": "u1",
                "conversation_type": "group",
                "group_id": "g1",
                "created_at": "2026-07-11 12:00",
                "message_text": "Water supply update",
            },
            {
                "message_id": "other-group",
                "user_id": "u1",
                "conversation_type": "group",
                "group_id": "g2",
                "created_at": "2026-07-09 12:00",
                "message_text": "Water supply update",
            },
            {
                "message_id": "same-source-irrelevant",
                "user_id": "u1",
                "conversation_type": "group",
                "group_id": "g1",
                "created_at": "2026-07-08 12:00",
                "message_text": "Birthday photos from dinner",
            },
        ]
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "message_id": "relevant",
                "message_opened": 1,
                "message_replied": 1,
                "notification_dismissed": 0,
                "muted_after_message": 0,
                "message_reported": 0,
            }
        ]
    )

    evidence = retrieve_evidence(incoming, history, events)

    assert evidence.message_ids == ("relevant",)
    assert evidence.usefulness_adjustment > 0
    assert evidence.risk_adjustment == 0
    assert evidence.items[0].age_days == 1
    assert evidence.items[0].reaction_polarity == "positive"
    assert evidence.items[0].similarity > 0


def test_reported_historical_message_adds_risk():
    incoming = {
        "user_id": "u1",
        "conversation_type": "personal",
        "sender_user_id": "sender1",
        "created_at": "2026-07-10 12:00",
        "message_text": "Verify your account",
    }
    history = _history(
        [
            {
                "message_id": "reported",
                "user_id": "u1",
                "conversation_type": "personal",
                "sender_user_id": "sender1",
                "created_at": "2026-07-09 12:00",
                "message_text": "Verify your account",
            }
        ]
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "message_id": "reported",
                "message_opened": 1,
                "message_replied": 0,
                "notification_dismissed": 0,
                "muted_after_message": 0,
                "message_reported": 1,
            }
        ]
    )

    evidence = retrieve_evidence(incoming, history, events)

    assert evidence.serialized_ids == "reported"
    assert evidence.risk_adjustment > 0
    assert evidence.usefulness_adjustment < 0


def test_retrieval_matches_semantic_paraphrase_without_shared_terms():
    incoming = {
        "user_id": "u1",
        "conversation_type": "business",
        "business_id": "b1",
        "created_at": "2026-07-10 12:00",
        "message_text": "Shipment update",
    }
    history = _history(
        [
            {
                "message_id": "delivery-history",
                "user_id": "u1",
                "conversation_type": "business",
                "business_id": "b1",
                "created_at": "2026-07-09 12:00",
                "message_text": "Delivery notice",
            }
        ]
    )
    events = pd.DataFrame(
        columns=[
            "user_id",
            "message_id",
            "message_opened",
            "message_replied",
            "notification_dismissed",
            "muted_after_message",
            "message_reported",
        ]
    )

    evidence = retrieve_evidence(incoming, history, events)

    assert evidence.message_ids == ("delivery-history",)
    assert evidence.max_similarity >= 0.5


def test_explicit_user_reaction_can_outweigh_small_recency_difference():
    incoming = {
        "user_id": "u1",
        "conversation_type": "personal",
        "sender_user_id": "sender1",
        "created_at": "2026-07-20 12:00",
        "message_text": "Project deadline update",
    }
    history = _history(
        [
            {
                "message_id": "recent-unread",
                "user_id": "u1",
                "conversation_type": "personal",
                "sender_user_id": "sender1",
                "created_at": "2026-07-19 12:00",
                "message_text": "Project deadline update",
            },
            {
                "message_id": "older-replied",
                "user_id": "u1",
                "conversation_type": "personal",
                "sender_user_id": "sender1",
                "created_at": "2026-07-10 12:00",
                "message_text": "Project deadline update",
            },
        ]
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "message_id": "older-replied",
                "message_opened": 1,
                "message_replied": 1,
                "notification_dismissed": 0,
                "muted_after_message": 0,
                "message_reported": 0,
            }
        ]
    )

    evidence = retrieve_evidence(incoming, history, events, limit=1)

    assert evidence.message_ids == ("older-replied",)


def test_behavioral_evidence_changes_low_value_routing():
    history = _history(
        [
            {
                "message_id": "dismissed",
                "user_id": "u1",
                "conversation_type": "group",
                "group_id": "g1",
                "created_at": "2026-07-09 12:00",
                "message_text": "General chat",
            }
        ]
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "message_id": "dismissed",
                "message_opened": 0,
                "message_replied": 0,
                "notification_dismissed": 1,
                "muted_after_message": 0,
                "message_reported": 0,
            }
        ]
    )
    context = DatasetContext(
        users=pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "notifications_dismissed_30d": 0,
                    "messages_reported_30d": 0,
                }
            ]
        ),
        groups=pd.DataFrame([{"group_id": "g1", "group_type": "coworker"}]),
        group_members=pd.DataFrame(columns=["group_id", "user_id", "role"]),
        business_accounts=pd.DataFrame(columns=["business_id", "verified"]),
        user_business_history=pd.DataFrame(
            columns=["user_id", "business_id", "allows_promotions"]
        ),
        message_history=history,
        message_events=events,
    )
    incoming = {
        "message_id": "incoming",
        "user_id": "u1",
        "conversation_type": "group",
        "group_id": "g1",
        "created_at": "2026-07-10 12:00",
        "message_text": "General chat",
    }

    result = classify_message(incoming, context)

    assert result["action"] == "mute"
    assert result["evidence_message_ids"] == "dismissed"
