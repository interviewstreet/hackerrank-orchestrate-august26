"""
context_builder.py

Responsible ONLY for assembling structured context ("case file") for a
single incoming WhatsApp message.

This module performs pure lookups against the Dataset object produced
by loader.py. It does NOT perform reasoning, classification, scoring,
retrieval of historical evidence, media analysis, OCR, speech
recognition, or any form of feature engineering.

Given one message row and a Dataset, ContextBuilder resolves the
related receiving user, group, group membership, business account,
user-business history, daily notification summary, and media metadata
(image/voice note) — returning everything as a single MessageContext
dataclass instance.

Note on terminology: "user_id" on a message refers to the receiving
user for whom this notification router is personalizing decisions.
The message originator is represented separately (e.g.
"sender_user_id") and is not the subject of the lookups in this
module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from loader import Dataset

#: Type alias for a single record represented as a plain dictionary.
Record = dict[str, Any]


@dataclass
class MessageContext:
    """
    Structured context ("case file") collected for a single incoming
    message.

    Attributes:
        message: The incoming message as a dictionary.
        user: The receiving user's record, or None if not found.
        group: The related group record, or None if not applicable.
        group_membership: The receiving user's membership record within
            the group, or None if not applicable.
        business: The related business account record, or None if not
            applicable.
        user_business: The receiving user's history with the business,
            or None if not applicable.
        notification_summary: The receiving user's daily notification
            summary record, or None if not found.
        image: The matching image metadata record, or None if not
            applicable.
        voice_note: The matching voice note metadata record, or None if
            not applicable.
        metadata: Lightweight, directly-derived metadata flags. Contains
            no scores, priorities, or reasoning output.
    """

    message: Record
    user: Record | None
    group: Record | None
    group_membership: Record | None
    business: Record | None
    user_business: Record | None
    notification_summary: Record | None
    image: Record | None
    voice_note: Record | None
    metadata: Record


class ContextBuilder:
    """
    Builds a MessageContext for exactly one incoming message by
    performing read-only lookups against a Dataset object.

    This class behaves as a database lookup layer only. It does not
    mutate the Dataset, modify any DataFrame, or perform any reasoning,
    retrieval, scoring, or media processing.
    """

    #: Columns that must be present on every message row for the
    #: builder to operate correctly.
    REQUIRED_MESSAGE_COLUMNS: tuple[str, ...] = (
        "message_id",
        "user_id",
        "conversation_type",
        "created_at",
    )

    def __init__(self, dataset: Dataset) -> None:
        """
        Initialize the ContextBuilder.

        Args:
            dataset: The Dataset object returned by loader.py.
        """
        self._dataset = dataset

    def build(self, message_id: str) -> MessageContext:
        """
        Build a MessageContext for a single incoming message.

        Args:
            message_row: A single row from messages.csv, either as a
                pandas Series (typical when iterating a DataFrame) or
                as a plain dictionary.

        Returns:
            MessageContext: The assembled context for this message.

        Raises:
            ValueError: If message_row is missing required columns.
        """
        message = self._get_message(message_id)
        self._validate_message(message)

        user = self._get_user(message)
        group = self._get_group(message)
        group_membership = self._get_group_membership(message, group)
        business = self._get_business(message)
        user_business = self._get_user_business(message, business)
        notification_summary = self._get_notification_summary(message)
        image = self._get_image(message)
        voice_note = self._get_voice_note(message)
        metadata = self._build_metadata(message, group, business)

        return MessageContext(
            message=message,
            user=user,
            group=group,
            group_membership=group_membership,
            business=business,
            user_business=user_business,
            notification_summary=notification_summary,
            image=image,
            voice_note=voice_note,
            metadata=metadata,
        )
    def _get_message(self, message_id: str) -> Record:
        """
        Retrieve exactly one message from messages.csv.

        Args:
            message_id: Identifier of the incoming message.

        Returns:
            Record: The matching message as a dictionary.

        Raises:
            ValueError: If no message with the given message_id exists.
        """
        matches = self._dataset.messages.loc[
            self._dataset.messages["message_id"] == message_id
        ]

        if matches.empty:
            raise ValueError(
                f"Message with message_id={message_id!r} was not found."
            )

        return matches.iloc[0].to_dict()
    def _validate_message(self, message: Record) -> None:
        """
        Ensure the message dictionary contains all required columns.

        Args:
            message: The message represented as a dictionary.

        Raises:
            ValueError: If any required column is missing.
        """
        missing_columns = [
            column for column in self.REQUIRED_MESSAGE_COLUMNS
            if column not in message
        ]

        if missing_columns:
            raise ValueError(
                f"message_row is missing required column(s): "
                f"{', '.join(missing_columns)}"
            )

    def _get_user(self, message: Record) -> Record | None:
        """Look up the receiving user's record in users.csv by user_id."""
        return self._lookup_single(
            self._dataset.users,
            {"user_id": message.get("user_id")},
        )

    def _get_group(self, message: Record) -> Record | None:
        """Look up the group record in groups.csv, if applicable."""
        if message.get("conversation_type") != "group":
            return None

        return self._lookup_single(
            self._dataset.groups,
            {"group_id": message.get("group_id")},
        )

    def _get_group_membership(
        self, message: Record, group: Record | None
    ) -> Record | None:
        """
        Look up the receiving user's membership record in
        group_members.csv, if a group was resolved.
        """
        if group is None:
            return None

        return self._lookup_single(
            self._dataset.group_members,
            {
                "user_id": message.get("user_id"),
                "group_id": message.get("group_id"),
            },
        )

    def _get_business(self, message: Record) -> Record | None:
        """Look up the business record in business_accounts.csv, if applicable."""
        if message.get("conversation_type") != "business":
            return None

        return self._lookup_single(
            self._dataset.business_accounts,
            {"business_id": message.get("business_id")},
        )

    def _get_user_business(
        self, message: Record, business: Record | None
    ) -> Record | None:
        """
        Look up the receiving user's history with the business in
        user_business_history.csv, if a business was resolved.
        """
        if business is None:
            return None

        return self._lookup_single(
            self._dataset.user_business_history,
            {
                "user_id": message.get("user_id"),
                "business_id": message.get("business_id"),
            },
        )

    def _get_notification_summary(self, message: Record) -> Record | None:
        """Look up the receiving user's daily notification summary record."""
        return self._lookup_single(
            self._dataset.daily_notification_summary,
            {"user_id": message.get("user_id")},
        )

    def _get_image(self, message: Record) -> Record | None:
        """
        Look up image metadata in images.csv by media_id, if this
        message's media_type is "image".
        """
        if message.get("media_type") != "image":
            return None

        media_id = message.get("media_id")

        if not self._has_value(media_id):
            return None

        return self._lookup_single(
            self._dataset.images,
            {"media_id": media_id},
        )

    def _get_voice_note(self, message: Record) -> Record | None:
        """
        Look up voice note metadata in voice_notes.csv by media_id, if
        this message's media_type is "voice".
        """
        if message.get("media_type") != "voice":
            return None

        media_id = message.get("media_id")

        if not self._has_value(media_id):
            return None

        return self._lookup_single(
            self._dataset.voice_notes,
            {"media_id": media_id},
        )

    def _build_metadata(
        self,
        message: Record,
        group: Record | None,
        business: Record | None,
    ) -> Record:
        """
        Build lightweight, directly-derived metadata flags for the
        message.

        Only cheap, directly-observable facts are included here. No
        scores, priorities, urgency, trust, or reasoning are computed.

        Args:
            message: The message represented as a dictionary.
            group: The resolved group record, or None.
            business: The resolved business record, or None.

        Returns:
            Record: A dictionary of metadata flags.
        """
        conversation_type = message.get("conversation_type")
        media_type = message.get("media_type")
        has_media = self._has_value(media_type)

        forwarded_count = message.get("forwarded_count", 0)
        has_forwarding = self._has_value(forwarded_count) and forwarded_count > 0

        text_content = message.get("message_text")
        has_text = self._has_value(text_content)

        return {
            "is_personal": conversation_type == "personal",
            "is_group": group is not None,
            "is_business": business is not None,
            "conversation_type": conversation_type,
            "has_media": has_media,
            "has_text": has_text,
            "media_type": media_type if has_media else None,
            "has_forwarding": has_forwarding,
        }

    @staticmethod
    def _has_value(value: Any) -> bool:
        """
        Determine whether a raw field value should be treated as
        present (i.e. not missing/NaN/empty).

        Args:
            value: The raw value to check.

        Returns:
            bool: True if the value is present, False otherwise.
        """
        if value is None:
            return False

        if pd.isna(value):
            return False

        if isinstance(value, str) and value.strip() == "":
            return False

        return True

    @classmethod
    def _lookup_single(
        cls, dataframe: pd.DataFrame, conditions: dict[str, Any]
    ) -> Record | None:
        """
        Look up a single matching row in a DataFrame based on exact
        column/value conditions.

        Args:
            dataframe: The DataFrame to search.
            conditions: Mapping of column name to required value. Any
                condition whose key is missing from the DataFrame's
                columns, or whose value is missing/NaN, causes the
                lookup to return None without searching.

        Returns:
            dict | None: The first matching row as a dictionary, or
                None if no match is found.
        """
        if any(column not in dataframe.columns for column in conditions):
            return None

        if not all(cls._has_value(value) for value in conditions.values()):
            return None

        mask = pd.Series(True, index=dataframe.index)
        for column, value in conditions.items():
            mask &= dataframe[column] == value

        matches = dataframe.loc[mask]

        if matches.empty:
            return None

        return matches.iloc[0].to_dict()

    @staticmethod
    def _to_dict(message_row: pd.Series | Record) -> Record:
        """
        Normalize a message row into a plain dictionary.

        Args:
            message_row: A pandas Series or a plain dictionary.

        Returns:
            Record: The message represented as a dictionary.
        """
        if isinstance(message_row, pd.Series):
            return message_row.to_dict()

        return dict(message_row)