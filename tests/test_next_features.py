import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.classifier import classify_message
from notification_router.context import get_context
from notification_router.evaluation import evaluate_samples
from notification_router.intent import parse_intent
from notification_router.retrieval import retrieve_evidence


def test_structured_intent_keeps_protective_otp_advisory_safe():
    intent = parse_intent(
        "Safety advisory: we will never ask for OTP or payment details.",
        "business",
    )

    assert intent.is_protective
    assert not intent.requests_sensitive_action
    assert intent.risk_adjustment < 0.8


def test_quiet_hours_suppress_weak_request_but_allow_strong_deadline():
    context = get_context()
    weak = classify_message(
        {
            "message_id": "quiet-weak",
            "user_id": "u_001",
            "conversation_type": "personal",
            "sender_user_id": "u_043",
            "created_at": "2026-08-01 23:30",
            "message_text": "Can you call now?",
            "forwarded_count": 0,
        },
        context,
    )
    strong = classify_message(
        {
            "message_id": "quiet-strong",
            "user_id": "u_001",
            "conversation_type": "personal",
            "sender_user_id": "u_043",
            "created_at": "2026-08-01 23:30",
            "message_text": "Urgent: can you call now? Deadline in 10 mins.",
            "forwarded_count": 0,
        },
        context,
    )

    assert weak["action"] != "notify"
    assert strong["action"] == "notify"


def test_cross_source_duplicates_capture_negative_reaction_pattern():
    incoming = {
        "user_id": "u1",
        "conversation_type": "group",
        "group_id": "g3",
        "created_at": "2026-07-10 12:00",
        "message_text": "Forward this blessing to ten friends",
    }
    history = pd.DataFrame(
        [
            {
                "message_id": "h1",
                "user_id": "u1",
                "conversation_type": "group",
                "group_id": "g1",
                "created_at": "2026-07-08 12:00",
                "message_text": "Forward this blessing to ten friends",
            },
            {
                "message_id": "h2",
                "user_id": "u1",
                "conversation_type": "group",
                "group_id": "g2",
                "created_at": "2026-07-09 12:00",
                "message_text": "Forward this blessing to ten friends",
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
                "muted_after_message": 1,
                "message_reported": 0,
            }
            for message_id in ("h1", "h2")
        ]
    )

    evidence = retrieve_evidence(incoming, history, events)

    assert evidence.message_ids == ()
    assert evidence.duplicate_count == 2
    assert evidence.negative_duplicate_count == 2


def test_evaluation_harness_reports_accuracy_and_confidence():
    samples = pd.read_csv(ROOT / "dataset" / "sample_messages.csv")
    samples = samples[samples["media_type"].isna()].head(3).reset_index(drop=True)

    report = evaluate_samples(samples, get_context())

    assert report["rows"] == 3
    assert 0 <= report["action_accuracy"] <= 1
    assert 0 <= report["type_accuracy"] <= 1
    assert "confidence_buckets" in report
