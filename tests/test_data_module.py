"""Normalized loading, immutable indexing, and context-resolution tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from notification_router.config import Settings
from notification_router.data import build_indexes, load_dataset
from notification_router.data.loaders import MESSAGE_COLUMNS, TableSpec, load_table


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings.from_environment()


@pytest.fixture(scope="module")
def tables(settings: Settings):  # type: ignore[no-untyped-def]
    return load_dataset(settings)


@pytest.fixture(scope="module")
def indexes(tables, settings: Settings):  # type: ignore[no-untyped-def]
    return build_indexes(tables, settings)


def test_all_tables_load_with_expected_counts(tables) -> None:  # type: ignore[no-untyped-def]
    assert len(tables.messages) == 110
    assert len(tables.output) == 110
    assert len(tables.sample_messages) == 30
    assert len(tables.users) == 54
    assert len(tables.groups) == 23
    assert len(tables.group_members) == 401
    assert len(tables.business_accounts) == 110
    assert len(tables.user_business_history) == 106
    assert len(tables.message_history) == 412
    assert len(tables.message_events) == 412
    assert len(tables.images) == 20
    assert len(tables.voice_notes) == 13
    assert len(tables.daily_notification_summary) == 756


def test_loader_normalizes_core_types(tables) -> None:  # type: ignore[no-untyped-def]
    assert pd.api.types.is_datetime64_any_dtype(tables.messages["created_at"])
    assert pd.api.types.is_integer_dtype(tables.messages["forwarded_count"])
    assert pd.api.types.is_bool_dtype(tables.message_events["message_opened"])
    assert pd.api.types.is_integer_dtype(tables.message_events["reaction_time_minutes"])
    assert tables.message_events["reaction_time_minutes"].isna().sum() == 134
    assert pd.api.types.is_datetime64_any_dtype(tables.groups["created_at"])
    assert pd.api.types.is_datetime64_any_dtype(
        tables.user_business_history["promotions_opted_out_at"]
    )
    assert tables.user_business_history["promotions_opted_out_at"].isna().sum() == 92
    assert pd.api.types.is_float_dtype(tables.sample_messages["confidence"])


def test_indexes_cover_unique_entities(indexes) -> None:  # type: ignore[no-untyped-def]
    assert len(indexes.target_messages) == 110
    assert len(indexes.sample_messages) == 30
    assert len(indexes.users) == 54
    assert len(indexes.groups) == 23
    assert len(indexes.group_members) == 401
    assert len(indexes.businesses) == 110
    assert len(indexes.business_history) == 106
    assert len(indexes.historical_messages) == 412
    assert len(indexes.events_by_message) == 412
    assert len(indexes.images) == 20
    assert len(indexes.voice_notes) == 13


def test_target_contexts_are_complete_and_user_scoped(indexes) -> None:  # type: ignore[no-untyped-def]
    for message_id in indexes.target_messages:
        context = indexes.context_for_target(message_id)
        user_id = context.message["user_id"]
        assert context.user["user_id"] == user_id
        assert context.historical_messages
        assert context.daily_notifications
        assert all(item.message["user_id"] == user_id for item in context.historical_messages)
        assert all(item.event["user_id"] == user_id for item in context.historical_messages)

        conversation_type = context.message["conversation_type"]
        if conversation_type == "group":
            assert context.group is not None
            assert context.receiver_membership is not None
            assert context.sender_membership is not None
        elif conversation_type == "business":
            assert context.business is not None

        if context.message["media_type"]:
            assert context.media_path and context.media_path.is_file()
        else:
            assert context.media_path is None


def test_history_and_daily_records_are_newest_first(indexes) -> None:  # type: ignore[no-untyped-def]
    for records in indexes.history_by_user.values():
        dates = [record["created_at"] for record in records]
        assert dates == sorted(dates, reverse=True)
    for records in indexes.daily_by_user.values():
        dates = [record["date"] for record in records]
        assert dates == sorted(dates, reverse=True)


def test_indexes_and_records_are_immutable(indexes) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(TypeError):
        indexes.users["new_user"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        indexes.users["u_001"]["messages_opened_30d"] = 0  # type: ignore[index]


def test_unknown_target_has_clear_error(indexes) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(KeyError, match="Unknown target message_id"):
        indexes.context_for_target("missing-message")


def test_loader_rejects_duplicate_unique_key(tmp_path: Path) -> None:
    rows = [
        {
            "message_id": "duplicate",
            "user_id": "u_001",
            "conversation_type": "personal",
            "group_id": "",
            "business_id": "",
            "sender_user_id": "u_002",
            "created_at": "2026-07-01 10:00",
            "message_text": "hello",
            "media_type": "",
            "media_id": "",
            "forwarded_count": "0",
        },
        {
            "message_id": "duplicate",
            "user_id": "u_001",
            "conversation_type": "personal",
            "group_id": "",
            "business_id": "",
            "sender_user_id": "u_003",
            "created_at": "2026-07-01 11:00",
            "message_text": "again",
            "media_type": "",
            "media_id": "",
            "forwarded_count": "0",
        },
    ]
    pd.DataFrame(rows, columns=MESSAGE_COLUMNS).to_csv(tmp_path / "messages.csv", index=False)
    spec = TableSpec(
        "messages.csv",
        MESSAGE_COLUMNS,
        unique_key="message_id",
        integer_columns=("forwarded_count",),
        datetime_columns=("created_at",),
    )
    with pytest.raises(ValueError, match="Duplicate message_id"):
        load_table(tmp_path, spec)
