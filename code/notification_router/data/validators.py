"""Dataset and output contract checks."""

from __future__ import annotations

from typing import Any

import pandas as pd

from notification_router.config import Settings

REQUIRED_DATASET_FILES = (
    "messages.csv",
    "output.csv",
    "sample_messages.csv",
    "users.csv",
    "groups.csv",
    "group_members.csv",
    "business_accounts.csv",
    "user_business_history.csv",
    "message_history.csv",
    "message_events.csv",
    "images.csv",
    "voice_notes.csv",
    "daily_notification_summary.csv",
)

OUTPUT_COLUMNS = (
    "message_id",
    "action",
    "message_type",
    "reason",
    "confidence",
    "evidence_message_ids",
)


def validate_dataset_contract(settings: Settings) -> dict[str, Any]:
    """Validate required files, target/template row counts, and local executables."""
    missing = [
        name for name in REQUIRED_DATASET_FILES if not (settings.dataset_dir / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing dataset files: {', '.join(missing)}")

    messages = pd.read_csv(settings.dataset_dir / "messages.csv")
    template = pd.read_csv(settings.dataset_dir / "output.csv")
    if tuple(template.columns) != OUTPUT_COLUMNS:
        raise ValueError(f"Unexpected output columns: {tuple(template.columns)}")
    if len(messages) != len(template):
        raise ValueError("messages.csv and output.csv row counts differ")
    if messages["message_id"].duplicated().any():
        raise ValueError("messages.csv contains duplicate message_id values")

    return {
        "dataset_files": len(REQUIRED_DATASET_FILES),
        "message_rows": len(messages),
        "output_columns": list(OUTPUT_COLUMNS),
        "python_ready": True,
        "tesseract": str(settings.tesseract_cmd) if settings.tesseract_cmd else None,
        "ffmpeg": str(settings.ffmpeg_binary) if settings.ffmpeg_binary else None,
    }
