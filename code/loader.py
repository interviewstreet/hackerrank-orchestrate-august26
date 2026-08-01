"""
Dataset loading and validation utilities.

This module is responsible for loading every dataset required by the
notification router. Future phases should only consume DatasetContext.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd
from loguru import logger

from config import (
    BUSINESS_ACCOUNTS_FILE,
    DAILY_NOTIFICATION_SUMMARY_FILE,
    GROUP_MEMBERS_FILE,
    GROUPS_FILE,
    IMAGES_FILE,
    MESSAGE_EVENTS_FILE,
    MESSAGE_HISTORY_FILE,
    MESSAGES_FILE,
    USER_BUSINESS_HISTORY_FILE,
    USERS_FILE,
    VOICE_NOTES_FILE,
)

from utils import (
    load_csv,
    validate_columns,
)

@dataclass(slots=True, frozen=True)
class DatasetContext:
    """
    Holds every dataset used throughout the application.

    Future phases should receive only this object rather
    than reading CSV files themselves.
    """

    messages: pd.DataFrame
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


REQUIRED_COLUMNS: Final[dict[str, list[str]]] = {
    "messages": [
        "message_id",
        "user_id",
        "conversation_type",
        "created_at",
    ],
    "users": [
        "do_not_disturb_window",
        "messages_opened_30d",
        "user_id",
        "messages_replied_30d",
        "notifications_dismissed_30d",
        "messages_reported_30d",
    ],  
    "groups": [
        "group_id",
    ],
    "group_members": [
        "group_id",
        "user_id",
    ],
    "business_accounts": [
        "business_id",
    ],
    "user_business_history": [
        "user_id",
        "business_id",
    ],
    "message_history": [
        "message_id",
    ],
    "message_events": [
        "message_id",
    ],
    "images": [
        "image_id",  
    ],
    "voice_notes": [
        "voice_note_id",  
    ],
    "daily_notification_summary": [
        "user_id",
    ],
}


def _load_and_validate_dataset(
    file_path: Path,
    dataset_name: str,
) -> pd.DataFrame:
    """
    Load and validate a dataset.
    """

    try:
        dataframe = load_csv(file_path)

        required_columns = REQUIRED_COLUMNS.get(dataset_name)
        if required_columns is None:
            raise ValueError(
                f"No validation schema found for '{dataset_name}'."
            )

        validate_columns(
            dataframe,
            required_columns,
            dataset_name,
        )

        logger.info(
            "✓ {} ({} rows)",
            file_path.name,
            len(dataframe),
        )

        return dataframe

    except Exception:
        logger.exception(
            "Failed to load dataset '{}'",
            dataset_name,
        )
        raise


def load_datasets() -> DatasetContext:
    """
    Load every dataset required by the application.

    Returns
    -------
    DatasetContext
    """
    SEPARATOR: Final[str] = "-" * 35
    logger.info(SEPARATOR)
    logger.info("Loading Dataset...\n")

    context = DatasetContext(
        messages=_load_and_validate_dataset(
            MESSAGES_FILE,
            "messages",
        ),
        users=_load_and_validate_dataset(
            USERS_FILE,
            "users",
        ),
        groups=_load_and_validate_dataset(
            GROUPS_FILE,
            "groups",
        ),
        group_members=_load_and_validate_dataset(
            GROUP_MEMBERS_FILE,
            "group_members",
        ),
        business_accounts=_load_and_validate_dataset(
            BUSINESS_ACCOUNTS_FILE,
            "business_accounts",
        ),
        user_business_history=_load_and_validate_dataset(
            USER_BUSINESS_HISTORY_FILE,
            "user_business_history",
        ),
        message_history=_load_and_validate_dataset(
            MESSAGE_HISTORY_FILE,
            "message_history",
        ),
        message_events=_load_and_validate_dataset(
            MESSAGE_EVENTS_FILE,
            "message_events",
        ),
        images=_load_and_validate_dataset(
            IMAGES_FILE,
            "images",
        ),
        voice_notes=_load_and_validate_dataset(
            VOICE_NOTES_FILE,
            "voice_notes",
        ),
        daily_notification_summary=_load_and_validate_dataset(
            DAILY_NOTIFICATION_SUMMARY_FILE,
            "daily_notification_summary",
        ),
    )

    logger.info("-----------------------------------")
    logger.success("All datasets loaded successfully.")

    return context


def log_dataset_summary(
    context: DatasetContext,
) -> None:
    """
    Log dataset statistics.
    """
    logger.info("\nDataset Loaded Successfully")

    logger.info("Messages              : {}", len(context.messages))
    logger.info("Users                 : {}", len(context.users))
    logger.info("Groups                : {}", len(context.groups))
    logger.info("Group Members         : {}", len(context.group_members))
    logger.info("Businesses            : {}", len(context.business_accounts))
    logger.info("Business History      : {}", len(context.user_business_history))
    logger.info("Historical Messages   : {}", len(context.message_history))
    logger.info("Message Events        : {}", len(context.message_events))
    logger.info("Images                : {}", len(context.images))
    logger.info("Voice Notes           : {}", len(context.voice_notes))
    logger.info("Daily Summary         : {}", len(context.daily_notification_summary))


__all__ = ["DatasetContext", "load_datasets", "log_dataset_summary"]