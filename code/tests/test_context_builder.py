from __future__ import annotations

from datetime import datetime
from pathlib import Path

from context_builder import (
    build_message_context,
    calculate_notification_fatigue,
    is_inside_dnd,
)
from data_loader import load_dataset
from schemas import MessageRecord


DATASET = Path(__file__).resolve().parents[2] / "dataset"


def test_dnd_window_crosses_midnight() -> None:
    assert is_inside_dnd(datetime(2026, 8, 2, 23, 30), "22:00-07:00")
    assert is_inside_dnd(datetime(2026, 8, 2, 6, 30), "22:00-07:00")
    assert not is_inside_dnd(datetime(2026, 8, 2, 12, 0), "22:00-07:00")


def test_zero_notification_fatigue_is_safe() -> None:
    assert calculate_notification_fatigue(0, 0) == 0.0
    assert calculate_notification_fatigue(4, 2) == 0.5


def test_context_captures_business_opt_out() -> None:
    bundle = load_dataset(DATASET)
    message = MessageRecord(
        message_id="synthetic-promotion",
        user_id="u_001",
        conversation_type="business",
        group_id=None,
        business_id="business_003",
        sender_user_id=None,
        created_at=datetime(2026, 7, 20, 12, 0),
        message_text="Weekend sale with 40% off.",
        media_type=None,
        media_id=None,
        forwarded_count=0,
    )

    context = build_message_context(bundle, message)

    assert context.business.business_id == "business_003"
    assert context.business.active_relationship
    assert context.business.promotion_opt_out
    assert not context.business.allows_promotions


def test_context_counts_only_prior_sender_messages() -> None:
    bundle = load_dataset(DATASET)
    historical = next(
        record.message
        for record in bundle.historical_records
        if record.message.sender_user_id is not None
    )
    message = MessageRecord(
        message_id="synthetic-known-sender",
        user_id=historical.user_id,
        conversation_type="personal",
        group_id=None,
        business_id=None,
        sender_user_id=historical.sender_user_id,
        created_at=datetime(2026, 8, 1, 12, 0),
        message_text="Can you call me later?",
        media_type=None,
        media_id=None,
        forwarded_count=0,
    )

    context = build_message_context(bundle, message)

    assert context.sender.known_sender
    assert context.sender.previous_message_count >= 1
