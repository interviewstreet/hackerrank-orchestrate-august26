"""Typed CSV loading and normalization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from notification_router.config import Settings

MESSAGE_COLUMNS = (
    "message_id",
    "user_id",
    "conversation_type",
    "group_id",
    "business_id",
    "sender_user_id",
    "created_at",
    "message_text",
    "media_type",
    "media_id",
    "forwarded_count",
)

SAMPLE_OUTPUT_COLUMNS = (
    "action",
    "message_type",
    "reason",
    "confidence",
    "evidence_message_ids",
)


@dataclass(frozen=True, slots=True)
class TableSpec:
    """Expected columns and conversions for one participant-facing CSV."""

    filename: str
    columns: tuple[str, ...]
    unique_key: str | None = None
    integer_columns: tuple[str, ...] = ()
    nullable_integer_columns: tuple[str, ...] = ()
    float_columns: tuple[str, ...] = ()
    nullable_float_columns: tuple[str, ...] = ()
    boolean_columns: tuple[str, ...] = ()
    datetime_columns: tuple[str, ...] = ()
    nullable_datetime_columns: tuple[str, ...] = ()
    date_columns: tuple[str, ...] = ()


TABLE_SPECS = {
    "messages": TableSpec(
        "messages.csv",
        MESSAGE_COLUMNS,
        unique_key="message_id",
        integer_columns=("forwarded_count",),
        datetime_columns=("created_at",),
    ),
    "output": TableSpec(
        "output.csv",
        (
            "message_id",
            "action",
            "message_type",
            "reason",
            "confidence",
            "evidence_message_ids",
        ),
        unique_key="message_id",
        nullable_float_columns=("confidence",),
    ),
    "sample_messages": TableSpec(
        "sample_messages.csv",
        MESSAGE_COLUMNS + SAMPLE_OUTPUT_COLUMNS,
        unique_key="message_id",
        integer_columns=("forwarded_count",),
        float_columns=("confidence",),
        datetime_columns=("created_at",),
    ),
    "users": TableSpec(
        "users.csv",
        (
            "user_id",
            "do_not_disturb_window",
            "messages_opened_30d",
            "messages_replied_30d",
            "notifications_dismissed_30d",
            "messages_reported_30d",
        ),
        unique_key="user_id",
        integer_columns=(
            "messages_opened_30d",
            "messages_replied_30d",
            "notifications_dismissed_30d",
            "messages_reported_30d",
        ),
    ),
    "groups": TableSpec(
        "groups.csv",
        (
            "group_id",
            "group_name",
            "group_type",
            "member_count",
            "admin_count",
            "created_at",
            "messages_30d",
        ),
        unique_key="group_id",
        integer_columns=("member_count", "admin_count", "messages_30d"),
        date_columns=("created_at",),
    ),
    "group_members": TableSpec(
        "group_members.csv",
        (
            "group_id",
            "user_id",
            "role",
            "joined_at",
            "messages_sent_30d",
            "messages_read_30d",
            "replies_sent_30d",
            "notifications_dismissed_30d",
            "group_muted_by_user",
        ),
        integer_columns=(
            "messages_sent_30d",
            "messages_read_30d",
            "replies_sent_30d",
            "notifications_dismissed_30d",
        ),
        boolean_columns=("group_muted_by_user",),
        date_columns=("joined_at",),
    ),
    "business_accounts": TableSpec(
        "business_accounts.csv",
        (
            "business_id",
            "display_name",
            "brand_name",
            "category",
            "verified",
            "official_domain",
            "domain_used_by_sender",
            "account_age_days",
            "messages_sent_30d",
            "user_reports_30d",
            "domain_used_by_sender_age_days",
        ),
        unique_key="business_id",
        integer_columns=(
            "account_age_days",
            "messages_sent_30d",
            "user_reports_30d",
            "domain_used_by_sender_age_days",
        ),
        boolean_columns=("verified",),
    ),
    "user_business_history": TableSpec(
        "user_business_history.csv",
        (
            "user_id",
            "business_id",
            "why_user_knows_account",
            "last_activity_at",
            "allows_promotions",
            "promotions_opted_out_at",
            "activity_count_180d",
            "messages_opened_30d",
            "messages_dismissed_30d",
            "messages_replied_30d",
            "last_reply_at",
        ),
        integer_columns=(
            "activity_count_180d",
            "messages_opened_30d",
            "messages_dismissed_30d",
            "messages_replied_30d",
        ),
        boolean_columns=("allows_promotions",),
        datetime_columns=("last_activity_at",),
        nullable_datetime_columns=("promotions_opted_out_at", "last_reply_at"),
    ),
    "message_history": TableSpec(
        "message_history.csv",
        MESSAGE_COLUMNS,
        unique_key="message_id",
        integer_columns=("forwarded_count",),
        datetime_columns=("created_at",),
    ),
    "message_events": TableSpec(
        "message_events.csv",
        (
            "user_id",
            "message_id",
            "message_opened",
            "message_replied",
            "reaction_time_minutes",
            "notification_dismissed",
            "muted_after_message",
            "message_reported",
        ),
        unique_key="message_id",
        nullable_integer_columns=("reaction_time_minutes",),
        boolean_columns=(
            "message_opened",
            "message_replied",
            "notification_dismissed",
            "muted_after_message",
            "message_reported",
        ),
    ),
    "images": TableSpec(
        "images.csv",
        ("image_id", "file_path"),
        unique_key="image_id",
    ),
    "voice_notes": TableSpec(
        "voice_notes.csv",
        ("voice_note_id", "file_path"),
        unique_key="voice_note_id",
    ),
    "daily_notification_summary": TableSpec(
        "daily_notification_summary.csv",
        ("user_id", "date", "notifications_sent", "notifications_dismissed"),
        integer_columns=("notifications_sent", "notifications_dismissed"),
        date_columns=("date",),
    ),
}


@dataclass(frozen=True, slots=True)
class DatasetTables:
    """All normalized participant-facing tables."""

    messages: pd.DataFrame
    output: pd.DataFrame
    sample_messages: pd.DataFrame
    users: pd.DataFrame
    groups: pd.DataFrame
    group_members: pd.DataFrame
    business_accounts: pd.DataFrame
    user_business_history: pd.DataFrame
    message_history: pd.DataFrame
    message_events: pd.DataFrame
    images: pd.DataFrame
    voice_notes: pd.DataFrame
    daily_notification_summary: pd.DataFrame


def _parse_numeric(
    frame: pd.DataFrame,
    column: str,
    *,
    filename: str,
    nullable: bool,
    integer: bool,
) -> None:
    raw = frame[column].replace("", pd.NA) if nullable else frame[column]
    try:
        converted = pd.to_numeric(raw, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value in {filename}:{column}") from exc
    if integer:
        frame[column] = converted.astype("Int64" if nullable else "int64")
    else:
        frame[column] = converted.astype("Float64" if nullable else "float64")


def _parse_boolean(frame: pd.DataFrame, column: str, *, filename: str) -> None:
    invalid = sorted(set(frame.loc[~frame[column].isin(("0", "1")), column]))
    if invalid:
        raise ValueError(f"Invalid boolean values in {filename}:{column}: {invalid}")
    frame[column] = frame[column].eq("1")


def _parse_datetime(
    frame: pd.DataFrame,
    column: str,
    *,
    filename: str,
    nullable: bool,
    date_only: bool,
) -> None:
    raw = frame[column].replace("", pd.NA) if nullable else frame[column]
    date_format = "%Y-%m-%d" if date_only else "%Y-%m-%d %H:%M"
    try:
        frame[column] = pd.to_datetime(raw, format=date_format, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid date value in {filename}:{column}") from exc


def load_table(dataset_dir: Path, spec: TableSpec) -> pd.DataFrame:
    """Load one CSV using explicit schema validation and normalized types."""
    path = dataset_dir / spec.filename
    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(frame.columns) != spec.columns:
        raise ValueError(
            f"Unexpected columns in {spec.filename}: expected {spec.columns}, "
            f"received {tuple(frame.columns)}"
        )
    if spec.unique_key and frame[spec.unique_key].duplicated().any():
        duplicate_mask = frame[spec.unique_key].duplicated()
        duplicates = sorted(frame.loc[duplicate_mask, spec.unique_key].unique())
        raise ValueError(f"Duplicate {spec.unique_key} values in {spec.filename}: {duplicates}")

    for column in spec.integer_columns:
        _parse_numeric(frame, column, filename=spec.filename, nullable=False, integer=True)
    for column in spec.nullable_integer_columns:
        _parse_numeric(frame, column, filename=spec.filename, nullable=True, integer=True)
    for column in spec.float_columns:
        _parse_numeric(frame, column, filename=spec.filename, nullable=False, integer=False)
    for column in spec.nullable_float_columns:
        _parse_numeric(frame, column, filename=spec.filename, nullable=True, integer=False)
    for column in spec.boolean_columns:
        _parse_boolean(frame, column, filename=spec.filename)
    for column in spec.datetime_columns:
        _parse_datetime(
            frame, column, filename=spec.filename, nullable=False, date_only=False
        )
    for column in spec.nullable_datetime_columns:
        _parse_datetime(frame, column, filename=spec.filename, nullable=True, date_only=False)
    for column in spec.date_columns:
        _parse_datetime(frame, column, filename=spec.filename, nullable=False, date_only=True)

    converted = {
        *spec.integer_columns,
        *spec.nullable_integer_columns,
        *spec.float_columns,
        *spec.nullable_float_columns,
        *spec.boolean_columns,
        *spec.datetime_columns,
        *spec.nullable_datetime_columns,
        *spec.date_columns,
    }
    for column in frame.columns:
        if column not in converted:
            frame[column] = frame[column].astype("string")
    return frame


def load_dataset(settings: Settings | None = None) -> DatasetTables:
    """Load and normalize all participant-facing CSV tables."""
    resolved = settings or Settings.from_environment()
    frames = {
        name: load_table(resolved.dataset_dir, spec) for name, spec in TABLE_SPECS.items()
    }
    return DatasetTables(**frames)
