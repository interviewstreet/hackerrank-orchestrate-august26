"""Fast user, sender, group, business, history, event, and media lookups."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeAlias

import pandas as pd

from notification_router.config import Settings
from notification_router.data.loaders import MESSAGE_COLUMNS, DatasetTables

Record: TypeAlias = Mapping[str, Any]


def _freeze_record(record: dict[str, Any]) -> Record:
    return MappingProxyType(record)


def _unique_records(frame: pd.DataFrame, key: str) -> Mapping[str, Record]:
    records = {
        str(record[key]): _freeze_record(record) for record in frame.to_dict(orient="records")
    }
    return MappingProxyType(records)


def _composite_records(
    frame: pd.DataFrame, first_key: str, second_key: str
) -> Mapping[tuple[str, str], Record]:
    records = {
        (str(record[first_key]), str(record[second_key])): _freeze_record(record)
        for record in frame.to_dict(orient="records")
    }
    return MappingProxyType(records)


def _group_records(
    frame: pd.DataFrame, key: str, *, sort_by: str | None = None
) -> Mapping[str, tuple[Record, ...]]:
    working = frame.sort_values(sort_by, ascending=False) if sort_by else frame
    grouped: dict[str, list[Record]] = {}
    for record in working.to_dict(orient="records"):
        grouped.setdefault(str(record[key]), []).append(_freeze_record(record))
    return MappingProxyType({group: tuple(records) for group, records in grouped.items()})


def _resolve_media_paths(
    frame: pd.DataFrame, id_column: str, dataset_dir: Path
) -> Mapping[str, Path]:
    dataset_root = dataset_dir.resolve()
    paths: dict[str, Path] = {}
    for record in frame.to_dict(orient="records"):
        media_path = (dataset_root / str(record["file_path"])).resolve()
        if not media_path.is_relative_to(dataset_root):
            raise ValueError(f"Media path escapes dataset directory: {record['file_path']}")
        if not media_path.is_file():
            raise FileNotFoundError(media_path)
        paths[str(record[id_column])] = media_path
    return MappingProxyType(paths)


@dataclass(frozen=True, slots=True)
class HistoricalMessage:
    """A historical message paired with the receiving user's recorded reaction."""

    message: Record
    event: Record


@dataclass(frozen=True, slots=True)
class MessageContext:
    """All context available for one target or sample message."""

    message: Record
    user: Record
    group: Record | None
    receiver_membership: Record | None
    sender_membership: Record | None
    business: Record | None
    business_history: Record | None
    historical_messages: tuple[HistoricalMessage, ...]
    daily_notifications: tuple[Record, ...]
    media_path: Path | None


@dataclass(frozen=True, slots=True)
class DatasetIndexes:
    """Immutable lookup indexes derived from normalized dataset tables."""

    target_messages: Mapping[str, Record]
    sample_messages: Mapping[str, Record]
    users: Mapping[str, Record]
    groups: Mapping[str, Record]
    group_members: Mapping[tuple[str, str], Record]
    businesses: Mapping[str, Record]
    business_history: Mapping[tuple[str, str], Record]
    historical_messages: Mapping[str, Record]
    history_by_user: Mapping[str, tuple[Record, ...]]
    events_by_message: Mapping[str, Record]
    images: Mapping[str, Path]
    voice_notes: Mapping[str, Path]
    daily_by_user: Mapping[str, tuple[Record, ...]]

    def context_for_target(self, message_id: str) -> MessageContext:
        """Resolve full context for a target message ID."""
        try:
            message = self.target_messages[message_id]
        except KeyError as exc:
            raise KeyError(f"Unknown target message_id: {message_id}") from exc
        return self.context_for_message(message)

    def context_for_sample(self, message_id: str) -> MessageContext:
        """Resolve full context for a solved sample message ID."""
        try:
            message = self.sample_messages[message_id]
        except KeyError as exc:
            raise KeyError(f"Unknown sample message_id: {message_id}") from exc
        return self.context_for_message(message)

    def context_for_message(self, message: Record) -> MessageContext:
        """Resolve full context for an already-loaded message record."""
        user_id = str(message["user_id"])
        try:
            user = self.users[user_id]
        except KeyError as exc:
            message_id = message["message_id"]
            raise KeyError(f"Unknown user_id on message {message_id}: {user_id}") from exc

        group_id = str(message["group_id"])
        sender_id = str(message["sender_user_id"])
        business_id = str(message["business_id"])
        group = self.groups.get(group_id) if group_id else None
        receiver_membership = self.group_members.get((group_id, user_id)) if group_id else None
        sender_membership = self.group_members.get((group_id, sender_id)) if group_id else None
        business = self.businesses.get(business_id) if business_id else None
        business_history = (
            self.business_history.get((user_id, business_id)) if business_id else None
        )

        history = tuple(
            HistoricalMessage(record, self.events_by_message[str(record["message_id"])])
            for record in self.history_by_user.get(user_id, ())
        )

        media_path: Path | None = None
        media_type = str(message["media_type"])
        media_id = str(message["media_id"])
        if media_type == "image":
            media_path = self.images.get(media_id)
        elif media_type == "voice":
            media_path = self.voice_notes.get(media_id)

        return MessageContext(
            message=message,
            user=user,
            group=group,
            receiver_membership=receiver_membership,
            sender_membership=sender_membership,
            business=business,
            business_history=business_history,
            historical_messages=history,
            daily_notifications=self.daily_by_user.get(user_id, ()),
            media_path=media_path,
        )


def build_indexes(tables: DatasetTables, settings: Settings | None = None) -> DatasetIndexes:
    """Build immutable, validated lookup indexes from normalized tables."""
    resolved = settings or Settings.from_environment()
    return DatasetIndexes(
        target_messages=_unique_records(tables.messages, "message_id"),
        sample_messages=_unique_records(
            tables.sample_messages.loc[:, MESSAGE_COLUMNS], "message_id"
        ),
        users=_unique_records(tables.users, "user_id"),
        groups=_unique_records(tables.groups, "group_id"),
        group_members=_composite_records(tables.group_members, "group_id", "user_id"),
        businesses=_unique_records(tables.business_accounts, "business_id"),
        business_history=_composite_records(
            tables.user_business_history, "user_id", "business_id"
        ),
        historical_messages=_unique_records(tables.message_history, "message_id"),
        history_by_user=_group_records(
            tables.message_history, "user_id", sort_by="created_at"
        ),
        events_by_message=_unique_records(tables.message_events, "message_id"),
        images=_resolve_media_paths(tables.images, "image_id", resolved.dataset_dir),
        voice_notes=_resolve_media_paths(
            tables.voice_notes, "voice_note_id", resolved.dataset_dir
        ),
        daily_by_user=_group_records(
            tables.daily_notification_summary, "user_id", sort_by="date"
        ),
    )
