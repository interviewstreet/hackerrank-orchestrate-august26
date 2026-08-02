import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.confidence import (
    ActionScores,
    calibrate_confidence,
)
from notification_router.semantic import semantic_similarity


SPEC = importlib.util.spec_from_file_location("router_main", CODE_DIR / "main.py")
router_main = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(router_main)
classify_message = router_main.classify_message


def test_semantic_similarity_recognizes_domain_paraphrases():
    delivery = semantic_similarity("Shipment update", "Delivery notice")
    security = semantic_similarity(
        "Account verification required",
        "Login code request",
    )
    school = semantic_similarity("School update", "Circular attached")
    unrelated = semantic_similarity("Shipment update", "Birthday dinner photos")

    assert delivery.combined > unrelated.combined
    assert security.combined > unrelated.combined
    assert school.combined > unrelated.combined
    assert delivery.shared_concepts == ("delivery",)
    assert security.shared_concepts == ("account_security",)
    assert school.shared_concepts == ("school_notice",)


def test_confidence_increases_with_action_margin_and_evidence():
    weak = calibrate_confidence(
        action="digest",
        scores=ActionScores(notify=0.40, digest=0.45, mute=0.39),
        evidence_strength=0.1,
        context_coverage=0.5,
        has_content=True,
        urgency=0.2,
        risk=0.1,
    )
    strong = calibrate_confidence(
        action="digest",
        scores=ActionScores(notify=0.15, digest=0.75, mute=0.1),
        evidence_strength=0.9,
        context_coverage=1.0,
        has_content=True,
        urgency=0.1,
        risk=0.0,
    )

    assert strong.value > weak.value
    assert strong.action_margin > weak.action_margin


def test_missing_media_content_caps_confidence():
    result = classify_message(
        {
            "message_id": "media-only",
            "user_id": "u_001",
            "conversation_type": "personal",
            "sender_user_id": "u_043",
            "created_at": "2026-08-01 10:00",
            "message_text": "",
            "media_type": "voice",
            "media_id": "vn_001",
            "forwarded_count": 0,
        }
    )

    assert result["confidence"] <= 0.6


def test_repeated_forward_is_not_allowed_to_notify():
    result = classify_message(
        {
            "message_id": "repeated-forward",
            "user_id": "u_001",
            "conversation_type": "group",
            "group_id": "group_002",
            "sender_user_id": "u_043",
            "created_at": "2026-08-01 10:00",
            "message_text": "Fwd as received. Share this useful message.",
            "forwarded_count": 8,
        }
    )

    assert result["action"] != "notify"
    assert result["message_type"] in {"forward", "spam"}


def test_indirect_personal_call_request_notifies():
    result = classify_message(
        {
            "message_id": "personal-call",
            "user_id": "u_001",
            "conversation_type": "personal",
            "sender_user_id": "u_043",
            "created_at": "2026-08-01 10:00",
            "message_text": "Can you call now?",
            "forwarded_count": 0,
        }
    )

    assert result["action"] == "notify"
    assert result["message_type"] == "urgent"


def test_admin_role_alone_does_not_make_generic_reminder_urgent():
    result = classify_message(
        {
            "message_id": "admin-noise",
            "user_id": "u_001",
            "conversation_type": "group",
            "group_id": "group_002",
            "sender_user_id": "u_043",
            "created_at": "2026-08-01 10:00",
            "message_text": "Reminder: this is the regular weekly reminder.",
            "forwarded_count": 0,
        }
    )

    assert result["action"] != "notify"
