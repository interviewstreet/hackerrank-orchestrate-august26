import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent.parent / "code"
sys.path.insert(0, str(CODE_DIR))

from data import loader  # noqa: E402
from decision import policy  # noqa: E402


def _bundle():
    return loader.load_all_csvs()


def _get_message(message_id: str) -> dict:
    df = loader.load_messages(CODE_DIR.parent / "dataset" / "messages.csv")
    return df[df["message_id"] == message_id].to_dict("records")[0]


def test_decide_clear_scam_case():
    bundle = _bundle()
    msg = _get_message("msg_091")
    decision = policy.decide(msg, msg.get("message_text", ""), bundle, [])
    assert decision["action"] == "mute"
    assert decision["message_type"] == "scam"


def test_decide_borderline_case_produces_valid_output():
    bundle = _bundle()
    msg = _get_message("msg_090")
    decision = policy.decide(msg, msg.get("message_text", ""), bundle, [])
    assert decision["action"] in ("notify", "digest", "mute")
    assert 0.0 <= decision["confidence"] <= 1.0
    assert decision["reason"]


def test_decide_missing_context_failure_case():
    bundle = _bundle()
    # A message referencing users/groups/businesses that don't exist anywhere
    # should still degrade gracefully rather than raising.
    fake_msg = {
        "message_id": "fake_001",
        "user_id": "nonexistent_user",
        "conversation_type": "personal",
        "group_id": "",
        "business_id": "",
        "sender_user_id": "nonexistent_sender",
        "created_at": "2026-07-31 10:00",
        "message_text": "Hey, are you free later?",
        "media_type": "",
        "media_id": "",
        "forwarded_count": "0",
    }
    decision = policy.decide(fake_msg, fake_msg["message_text"], bundle, [])
    assert decision["action"] in ("notify", "digest", "mute")
    assert decision["evidence_message_ids"] == "none"
