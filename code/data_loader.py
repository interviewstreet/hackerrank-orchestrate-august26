"""Load, validate and index every participant-facing dataset table.

The loader is intentionally strict. A malformed dataset should fail before any
prediction is produced rather than silently dropping rows or inventing values.
It also creates the lookup indexes consumed by later stages so they do not need
to perform repeated CSV scans.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterable

from config import REQUIRED_CSV_COLUMNS
from schemas import DatasetBundle, HistoricalRecord, MessageRecord


class DatasetError(ValueError):
    """Raised when the participant-facing dataset violates its expected contract."""


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise DatasetError(f"Required file is missing: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise DatasetError(f"CSV has no header: {path}")
        return list(reader.fieldnames), [dict(row) for row in reader]


def _validate_columns(filename: str, columns: Iterable[str]) -> None:
    expected = REQUIRED_CSV_COLUMNS[filename]
    actual = set(columns)
    missing = expected - actual
    if missing:
        raise DatasetError(f"{filename} is missing columns: {sorted(missing)}")


def _optional(value: str | None) -> str | None:
    value = (value or "").strip()
    return value or None


def _integer(value: str | None, *, field: str) -> int:
    try:
        return int((value or "0").strip() or 0)
    except ValueError as exc:
        raise DatasetError(f"Invalid integer for {field}: {value!r}") from exc


def _timestamp(value: str, *, field: str = "created_at") -> datetime:
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d %H:%M")
    except (AttributeError, ValueError) as exc:
        raise DatasetError(f"Invalid timestamp for {field}: {value!r}") from exc


def message_from_row(row: dict[str, str]) -> MessageRecord:
    """Convert either an incoming or historical CSV row into one shared schema."""

    return MessageRecord(
        message_id=row["message_id"].strip(),
        user_id=row["user_id"].strip(),
        conversation_type=row["conversation_type"].strip(),
        group_id=_optional(row.get("group_id")),
        business_id=_optional(row.get("business_id")),
        sender_user_id=_optional(row.get("sender_user_id")),
        created_at=_timestamp(row["created_at"]),
        message_text=(row.get("message_text") or "").strip(),
        media_type=_optional(row.get("media_type")),
        media_id=_optional(row.get("media_id")),
        forwarded_count=_integer(row.get("forwarded_count"), field="forwarded_count"),
    )


def _index_unique(rows: list[dict[str, str]], key: str, filename: str) -> dict[str, dict[str, str]]:
    """Build a lookup table and reject ambiguous duplicate primary keys."""

    result: dict[str, dict[str, str]] = {}
    for row in rows:
        value = row[key].strip()
        if not value:
            raise DatasetError(f"{filename} contains an empty {key}")
        if value in result:
            raise DatasetError(f"{filename} contains duplicate {key}: {value}")
        result[value] = row
    return result


def _safe_media_path(dataset_dir: Path, relative_path: str) -> Path:
    """Resolve media without allowing CSV paths to escape ``dataset/media``."""

    media_root = (dataset_dir / "media").resolve()
    candidate = (dataset_dir / relative_path).resolve()
    if media_root not in candidate.parents:
        raise DatasetError(f"Media path escapes dataset/media: {relative_path}")
    if not candidate.is_file():
        raise DatasetError(f"Referenced media file does not exist: {relative_path}")
    return candidate


def load_dataset(dataset_dir: str | Path) -> DatasetBundle:
    """Load all tables, validate cross-table relationships and build indexes."""

    dataset_dir = Path(dataset_dir).expanduser().resolve()
    if not dataset_dir.is_dir():
        raise DatasetError(f"Dataset directory does not exist: {dataset_dir}")

    # Validate every table before constructing any decision inputs.
    tables: dict[str, list[dict[str, str]]] = {}
    for filename in REQUIRED_CSV_COLUMNS:
        columns, rows = _read_csv(dataset_dir / filename)
        _validate_columns(filename, columns)
        tables[filename] = rows

    messages = [message_from_row(row) for row in tables["messages.csv"]]
    message_ids = [message.message_id for message in messages]
    if len(message_ids) != len(set(message_ids)):
        raise DatasetError("messages.csv contains duplicate message_id values")

    users = _index_unique(tables["users.csv"], "user_id", "users.csv")
    groups = _index_unique(tables["groups.csv"], "group_id", "groups.csv")
    businesses = _index_unique(tables["business_accounts.csv"], "business_id", "business_accounts.csv")

    group_members: dict[tuple[str, str], dict[str, str]] = {}
    for row in tables["group_members.csv"]:
        key = (row["user_id"].strip(), row["group_id"].strip())
        if key in group_members:
            raise DatasetError(f"Duplicate group membership: {key}")
        group_members[key] = row

    user_business_history: dict[tuple[str, str], dict[str, str]] = {}
    for row in tables["user_business_history.csv"]:
        key = (row["user_id"].strip(), row["business_id"].strip())
        if key in user_business_history:
            raise DatasetError(f"Duplicate user-business relationship: {key}")
        user_business_history[key] = row

    # Historical messages and reaction events form one logical record. The
    # recipient-consistency check prevents attaching another user's behaviour.
    event_by_message = _index_unique(tables["message_events.csv"], "message_id", "message_events.csv")
    historical_records: list[HistoricalRecord] = []
    history_by_id: dict[str, HistoricalRecord] = {}
    for row in tables["message_history.csv"]:
        message = message_from_row(row)
        event = event_by_message.get(message.message_id)
        if event is None:
            raise DatasetError(f"Historical message has no event: {message.message_id}")
        if event["user_id"].strip() != message.user_id:
            raise DatasetError(f"History/event user mismatch for {message.message_id}")
        record = HistoricalRecord(message=message, event=event)
        if message.message_id in history_by_id:
            raise DatasetError(f"Duplicate historical message ID: {message.message_id}")
        historical_records.append(record)
        history_by_id[message.message_id] = record

    if set(event_by_message) != set(history_by_id):
        extras = sorted(set(event_by_message) - set(history_by_id))
        raise DatasetError(f"message_events.csv contains unmatched IDs: {extras[:5]}")

    images = {
        row["image_id"].strip(): _safe_media_path(dataset_dir, row["file_path"].strip())
        for row in tables["images.csv"]
    }
    voice_notes = {
        row["voice_note_id"].strip(): _safe_media_path(dataset_dir, row["file_path"].strip())
        for row in tables["voice_notes.csv"]
    }

    for message in messages:
        if message.media_type == "image" and message.media_id not in images:
            raise DatasetError(f"Unknown image media_id on {message.message_id}: {message.media_id}")
        if message.media_type == "voice" and message.media_id not in voice_notes:
            raise DatasetError(f"Unknown voice media_id on {message.message_id}: {message.media_id}")

    daily_summaries: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in tables["daily_notification_summary.csv"]:
        daily_summaries[row["user_id"].strip()].append(row)
    for rows in daily_summaries.values():
        rows.sort(key=lambda item: item["date"])

    return DatasetBundle(
        dataset_dir=dataset_dir,
        messages=messages,
        sample_rows=tables["sample_messages.csv"],
        users=users,
        groups=groups,
        group_members=group_members,
        businesses=businesses,
        user_business_history=user_business_history,
        historical_records=historical_records,
        history_by_id=history_by_id,
        images=images,
        voice_notes=voice_notes,
        daily_summaries=dict(daily_summaries),
    )
