from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd

from notification_router.context import DatasetContext


OUTPUT_COLUMNS = [
    "message_id",
    "action",
    "message_type",
    "reason",
    "confidence",
    "evidence_message_ids",
]
REQUIRED_DATA_FILES = {
    "messages.csv",
    "users.csv",
    "groups.csv",
    "group_members.csv",
    "business_accounts.csv",
    "user_business_history.csv",
    "message_history.csv",
    "message_events.csv",
    "daily_notification_summary.csv",
    "images.csv",
    "voice_notes.csv",
}
MESSAGE_COLUMNS = {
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
}
ALLOWED_ACTIONS = {"notify", "digest", "mute"}
ALLOWED_TYPES = {
    "personal",
    "urgent",
    "event",
    "payment",
    "business_update",
    "promotion",
    "greeting",
    "forward",
    "spam",
    "scam",
    "unknown",
}


class ValidationError(ValueError):
    pass


def validate_dataset_files(data_dir: Path) -> None:
    missing = sorted(
        name
        for name in REQUIRED_DATA_FILES
        if not (data_dir / name).is_file()
    )
    if missing:
        raise ValidationError(
            f"dataset is missing required files: {missing}"
        )


def _require_columns(
    frame: pd.DataFrame,
    required: set[str],
    name: str,
) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise ValidationError(
            f"{name} is missing required columns: {sorted(missing)}"
        )


def validate_messages(messages: pd.DataFrame) -> None:
    _require_columns(messages, MESSAGE_COLUMNS, "messages")
    if messages["message_id"].isna().any():
        raise ValidationError("messages contains an empty message_id")
    if messages["message_id"].duplicated().any():
        raise ValidationError("messages contains duplicate message_id values")
    if messages["user_id"].isna().any():
        raise ValidationError("messages contains an empty user_id")
    if not messages["conversation_type"].isin(
        {"personal", "group", "business"}
    ).all():
        raise ValidationError("messages contains an invalid conversation_type")
    media_types = messages["media_type"].dropna()
    if not media_types.isin({"image", "voice"}).all():
        raise ValidationError("messages contains an invalid media_type")
    timestamps = pd.to_datetime(messages["created_at"], errors="coerce")
    if timestamps.isna().any():
        raise ValidationError("messages contains an invalid created_at")


def validate_context(context: DatasetContext) -> None:
    requirements = {
        "users": (context.users, {"user_id"}),
        "groups": (context.groups, {"group_id"}),
        "group_members": (
            context.group_members,
            {"group_id", "user_id", "role"},
        ),
        "business_accounts": (
            context.business_accounts,
            {"business_id"},
        ),
        "user_business_history": (
            context.user_business_history,
            {"user_id", "business_id"},
        ),
        "message_history": (
            context.message_history,
            {
                "message_id",
                "user_id",
                "created_at",
                "conversation_type",
            },
        ),
        "message_events": (
            context.message_events,
            {"user_id", "message_id"},
        ),
    }
    for name, (frame, columns) in requirements.items():
        _require_columns(frame, columns, name)
    primary_keys = {
        "users": (context.users, "user_id"),
        "groups": (context.groups, "group_id"),
        "business_accounts": (
            context.business_accounts,
            "business_id",
        ),
        "message_history": (
            context.message_history,
            "message_id",
        ),
        "images": (context.images, "image_id"),
        "voice_notes": (context.voice_notes, "voice_note_id"),
    }
    for name, (frame, column) in primary_keys.items():
        if frame[column].isna().any() or frame[column].duplicated().any():
            raise ValidationError(
                f"{name} contains an empty or duplicate {column}"
            )
    if context.message_history["created_at"].isna().any():
        raise ValidationError(
            "message_history contains an invalid created_at"
        )


def _same_source(current: pd.Series, prior: pd.Series) -> bool:
    conversation_type = current["conversation_type"]
    if conversation_type == "group":
        return current["group_id"] == prior["group_id"]
    if conversation_type == "business":
        return current["business_id"] == prior["business_id"]
    return current["sender_user_id"] == prior["sender_user_id"]


def validate_output(
    messages: pd.DataFrame,
    output: pd.DataFrame,
    context: DatasetContext,
) -> None:
    if list(output.columns) != OUTPUT_COLUMNS:
        raise ValidationError(
            f"output columns must be exactly {OUTPUT_COLUMNS}"
        )
    if output["message_id"].duplicated().any():
        raise ValidationError("output contains duplicate message_id values")
    if set(output["message_id"]) != set(messages["message_id"]):
        raise ValidationError(
            "output must contain exactly one row for every input message_id"
        )
    if list(output["message_id"]) != list(messages["message_id"]):
        raise ValidationError(
            "output rows must preserve input message order"
        )
    if not output["action"].isin(ALLOWED_ACTIONS).all():
        raise ValidationError("output contains an invalid action")
    if not output["message_type"].isin(ALLOWED_TYPES).all():
        raise ValidationError("output contains an invalid message_type")
    confidence = pd.to_numeric(output["confidence"], errors="coerce")
    if confidence.isna().any() or not confidence.between(0, 1).all():
        raise ValidationError("output confidence must be between 0 and 1")
    if output["reason"].fillna("").str.strip().eq("").any():
        raise ValidationError("output contains an empty reason")

    incoming = messages.set_index("message_id")
    history = context.message_history.set_index("message_id")
    for row in output.itertuples(index=False):
        if row.evidence_message_ids == "none":
            continue
        evidence_ids = str(row.evidence_message_ids).split(";")
        if not 1 <= len(evidence_ids) <= 3:
            raise ValidationError(
                f"{row.message_id} must reference one to three evidence IDs"
            )
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValidationError(
                f"{row.message_id} contains duplicate evidence IDs"
            )
        current = incoming.loc[row.message_id]
        for evidence_id in evidence_ids:
            if evidence_id not in history.index:
                raise ValidationError(
                    f"{row.message_id} references unknown evidence {evidence_id}"
                )
            prior = history.loc[evidence_id]
            if prior["user_id"] != current["user_id"]:
                raise ValidationError(
                    f"{evidence_id} belongs to a different user"
                )
            if pd.Timestamp(prior["created_at"]) >= pd.Timestamp(
                current["created_at"]
            ):
                raise ValidationError(
                    f"{evidence_id} is not earlier than {row.message_id}"
                )
            if not _same_source(current, prior):
                raise ValidationError(
                    f"{evidence_id} does not match the message source"
                )


def write_output_atomic(output: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            suffix=".csv",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = handle.name
            output.to_csv(handle, index=False)
        os.replace(temporary_path, path)
    finally:
        if temporary_path and Path(temporary_path).exists():
            Path(temporary_path).unlink()
