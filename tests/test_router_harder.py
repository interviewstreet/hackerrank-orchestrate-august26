"""Harder regression cases against sample_messages / problem contract.

These intentionally assert correct product behavior. Several should fail on the
current keyword-score classifier — that is the point.
"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

MODULE_PATH = ROOT / "code" / "main.py"
SPEC = importlib.util.spec_from_file_location("router_main", MODULE_PATH)
router_main = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(router_main)
classify_message = router_main.classify_message

from notification_router.classifier import classify_message as notification_classify
from notification_router.context import DatasetContext

SAMPLE = pd.read_csv(ROOT / "dataset" / "sample_messages.csv")
MESSAGES = pd.read_csv(ROOT / "dataset" / "messages.csv")


def _sample(message_id: str) -> dict:
    return SAMPLE[SAMPLE["message_id"] == message_id].iloc[0].to_dict()


def _real(message_id: str) -> dict:
    return MESSAGES[MESSAGES["message_id"] == message_id].iloc[0].to_dict()


def test_sample_deadline_work_message_notifies():
    """Deadline + direct ask in a work group must notify, not mute via dismissal penalty."""
    result = classify_message(_sample("sample_msg_003"))
    assert result["action"] == "notify"
    assert result["message_type"] == "urgent"


def test_uses_sender_admin_role_not_recipient():
    """Trust should come from the sender being an admin, not the receiving user."""
    message = {
        "message_id": "hard_admin_sender",
        "user_id": "u_006",  # member in group_003
        "sender_user_id": "u_045",  # admin in group_003
        "conversation_type": "group",
        "group_id": "group_003",
        "message_text": (
            "Route B parents, small change for today. Bus is leaving 15 mins early. "
            "Pls keep kids down by 7:35 and reply once if absent."
        ),
    }
    result = classify_message(message)
    assert result["action"] == "notify"


def test_greeting_is_not_labeled_promotion():
    result = classify_message(_sample("sample_msg_009"))
    assert result["action"] == "digest"
    assert result["message_type"] == "greeting"


def test_plain_greeting_in_group_is_digest_not_mute():
    message = {
        "message_id": "plain_greeting",
        "user_id": "u_001",
        "conversation_type": "group",
        "group_id": "group_001",
        "sender_user_id": "u_005",
        "created_at": "2026-08-02 09:10:00",
        "message_text": "Good morning everyone wishing you a peaceful day.",
        "media_type": None,
        "media_id": None,
        "forwarded_count": 0,
    }
    result = classify_message(message)
    assert result["action"] == "digest"
    assert result["message_type"] == "greeting"


def test_business_order_update_is_not_promotion():
    result = classify_message(_sample("sample_msg_004"))
    assert result["action"] == "notify"
    assert result["message_type"] == "business_update"


def test_real_msg_023_is_not_forced_to_digest_by_fabricated_text():
    """Existing unit test invents promo text for msg_023; real row is a bank update."""
    result = classify_message(_real("msg_023"))
    assert result["message_type"] != "promotion"
    # At minimum: do not treat a payment/account update as a sale digest.
    assert not (
        result["action"] == "digest" and result["message_type"] == "promotion"
    )


def test_voice_note_without_text_is_not_default_promotion():
    result = classify_message(_sample("sample_msg_041"))
    assert result["message_type"] != "promotion"
    assert result["action"] in {"notify", "digest", "mute"}


def test_safety_advisory_image_is_not_scam_just_because_otp_mentioned():
    """Mentions of OTP in a safety advisory should not auto-scam the message."""
    result = classify_message(_sample("sample_msg_048"))
    assert result["action"] == "digest"
    assert result["message_type"] != "scam"


def test_output_contract_columns_and_coverage():
    rows = router_main.generate_output(MESSAGES.to_dict(orient="records"))
    assert len(rows) == len(MESSAGES)
    assert {r["message_id"] for r in rows} == set(MESSAGES["message_id"])
    for row in rows:
        assert set(row) == {
            "message_id",
            "action",
            "message_type",
            "reason",
            "confidence",
            "evidence_message_ids",
        }
        assert row["action"] in {"notify", "digest", "mute"}
        assert 0 <= float(row["confidence"]) <= 1
        print(row["confidence"])


def test_evidence_from_history_can_rescue_a_borderline_business_message():
    """Historical positive engagement should prevent a low-signal business update from being muted."""
    context = DatasetContext(
        users=pd.DataFrame(
            [{
                "user_id": "u_900",
                "do_not_disturb_window": "23:00-08:00",
                "messages_opened_30d": 20,
                "messages_replied_30d": 3,
                "notifications_dismissed_30d": 18,
                "messages_reported_30d": 0,
            }]
        ),
        groups=pd.DataFrame(columns=["group_id", "group_name", "group_type", "member_count", "admin_count", "created_at", "messages_30d"]),
        group_members=pd.DataFrame(columns=["group_id", "user_id", "role", "joined_at", "messages_sent_30d", "messages_read_30d", "replies_sent_30d", "notifications_dismissed_30d", "group_muted_by_user"]),
        business_accounts=pd.DataFrame(
            [{
                "business_id": "business_900",
                "display_name": "Test Business",
                "brand_name": "Test Business",
                "category": "retail",
                "verified": 0,
                "official_domain": "test.example",
                "domain_used_by_sender": "test.example",
                "account_age_days": 300,
                "messages_sent_30d": 10,
                "user_reports_30d": 0,
                "domain_used_by_sender_age_days": 300,
            }]
        ),
        user_business_history=pd.DataFrame(
            [{
                "user_id": "u_900",
                "business_id": "business_900",
                "why_user_knows_account": "recent_purchase",
                "last_activity_at": "2026-08-01 09:00:00",
                "allows_promotions": 0,
                "promotions_opted_out_at": "2026-08-01 09:00:00",
                "activity_count_180d": 4,
                "messages_opened_30d": 2,
                "messages_dismissed_30d": 1,
                "messages_replied_30d": 1,
                "last_reply_at": "2026-08-01 09:00:00",
            }]
        ),
        message_history=pd.DataFrame(
            [{
                "message_id": "hist_001",
                "user_id": "u_900",
                "conversation_type": "business",
                "group_id": None,
                "business_id": "business_900",
                "sender_user_id": None,
                "created_at": "2026-07-31 10:00:00",
                "message_text": "Your shipment update is ready for review.",
                "media_type": None,
                "media_id": None,
                "forwarded_count": 0,
            }]
        ),
        message_events=pd.DataFrame(
            [{
                "user_id": "u_900",
                "message_id": "hist_001",
                "message_opened": 1,
                "message_replied": 1,
                "reaction_time_minutes": 3.0,
                "notification_dismissed": 0,
                "muted_after_message": 0,
                "message_reported": 0,
            }]
        ),
    )

    message = {
        "message_id": "incoming_900",
        "user_id": "u_900",
        "conversation_type": "business",
        "group_id": None,
        "business_id": "business_900",
        "sender_user_id": None,
        "created_at": "2026-08-02 10:00:00",
        "message_text": "A quick update about your shipment.",
        "media_type": None,
        "media_id": None,
        "forwarded_count": 0,
    }

    result = notification_classify(message, context)

    assert result["action"] == "digest"
    assert result["evidence_message_ids"] == "hist_001"
    assert result["confidence"] >= 0.6


def test_protective_language_should_not_auto_mute():
    """A safety advisory mentioning OTP should still be treated as informational."""
    message = {
        "message_id": "protective_1",
        "user_id": "u_010",
        "conversation_type": "business",
        "group_id": None,
        "business_id": "business_005",
        "sender_user_id": None,
        "created_at": "2026-08-02 10:00:00",
        "message_text": "Safety advisory: we will never ask for your OTP or password. Please do not share it.",
        "media_type": None,
        "media_id": None,
        "forwarded_count": 0,
    }
    result = classify_message(message)
    assert result["action"] == "digest"
    assert result["message_type"] != "scam"


def test_forwarded_repeated_noise_should_be_downranked():
    """Repeated forwarded content should not trigger high urgency just because it is in a group."""
    message = {
        "message_id": "forward_noise",
        "user_id": "u_001",
        "conversation_type": "group",
        "group_id": "group_001",
        "sender_user_id": "u_051",
        "created_at": "2026-08-02 10:00:00",
        "message_text": "Fwd as received: drink warm water every hour and share to family groups too.",
        "media_type": None,
        "media_id": None,
        "forwarded_count": 6,
    }
    result = classify_message(message)
    assert result["action"] in {"digest", "mute"}
    assert result["message_type"] != "urgent"


def test_admin_role_should_not_override_clear_low_value_content():
    """Admin role should help, but it should not force notify for ordinary low-value chatter."""
    message = {
        "message_id": "admin_noise",
        "user_id": "u_006",
        "conversation_type": "group",
        "group_id": "group_003",
        "sender_user_id": "u_045",
        "created_at": "2026-08-02 10:00:00",
        "message_text": "Good morning everyone, wishing you a peaceful day.",
        "media_type": None,
        "media_id": None,
        "forwarded_count": 0,
    }
    result = classify_message(message)
    assert result["action"] == "digest"
