import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent.parent / "code"
sys.path.insert(0, str(CODE_DIR))

from decision import rules_engine as engine  # noqa: E402


def test_classify_message_type_expected():
    assert engine.classify_message_type("Meeting at 5pm tomorrow, don't forget", "personal", False, False, 0) == "event"
    assert engine.classify_message_type("50% off everything, shop now!", "business", False, False, 0) == "promotion"


def test_classify_message_type_negated_urgency_edge():
    # Contains the word "urgent" but explicitly negated -> should not be urgent.
    result = engine.classify_message_type("Nothing urgent, just checking in", "personal", False, False, 0)
    assert result != "urgent"


def test_classify_message_type_scam_override_failure_case():
    # Even with clearly non-scam-sounding text, an upstream is_scam=True must win.
    assert engine.classify_message_type("Hey, how are you?", "personal", True, False, 0) == "scam"


def test_base_action_score_clear_notify():
    result = engine.base_action_score(
        message_type="urgent",
        sender_trust={"verified": True, "is_admin": True},
        recipient_state={"dismiss_rate": 0.0, "report_rate": 0.0},
        group_state={"is_group_muted": False},
        repetition={"is_repeated": False},
        is_quiet_hours=False,
        is_saturated=False,
        has_business_relationship=False,
        allows_promotions=False,
        direct_mention=True,
    )
    assert result["action"] == "notify"


def test_base_action_score_clear_mute():
    result = engine.base_action_score(
        message_type="promotion",
        sender_trust={"verified": False, "is_admin": False},
        recipient_state={"dismiss_rate": 0.9, "report_rate": 0.0},
        group_state={"is_group_muted": True},
        repetition={"is_repeated": True},
        is_quiet_hours=True,
        is_saturated=True,
        has_business_relationship=True,
        allows_promotions=False,
        direct_mention=False,
    )
    assert result["action"] == "mute"
