"""
Dataset Loader Agent

Responsible for loading, validating, and indexing all CSV datasets.
Builds the EntityGraph for efficient lookups during routing.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, TypeVar

from pydantic import ValidationError

from code.config import Config, get_config
from code.models.entities import (
    BusinessAccount,
    ConversationType,
    DailyNotificationSummary,
    Group,
    GroupMember,
    ImageMetadata,
    MemberRole,
    Message,
    MessageEvent,
    SampleMessage,
    User,
    UserBusinessHistory,
    VoiceNoteMetadata,
)
from code.models.graph import EntityGraph
from code.utils.logging import LogContext, get_logger, log_operation

T = TypeVar("T")

logger = get_logger("data_loader")


class DataLoadError(Exception):
    """Exception raised when data loading fails."""

    def __init__(self, file_path: Path, message: str, row: int | None = None):
        self.file_path = file_path
        self.row = row
        detail = f"Error loading {file_path}"
        if row is not None:
            detail += f" at row {row}"
        detail += f": {message}"
        super().__init__(detail)


class DataValidationError(Exception):
    """Exception raised when data validation fails."""

    def __init__(self, entity_type: str, errors: list[str]):
        self.entity_type = entity_type
        self.errors = errors
        super().__init__(f"Validation failed for {entity_type}: {len(errors)} errors")


class DatasetLoader:
    """
    Loads and validates all dataset CSV files.

    Usage:
        loader = DatasetLoader()
        graph = loader.load_all()
    """

    def __init__(self, config: Config | None = None):
        """
        Initialize the dataset loader.

        Args:
            config: Configuration object (uses global config if not provided)
        """
        self.config = config or get_config()
        self.graph = EntityGraph()
        self._validation_errors: list[str] = []

    def _parse_datetime(self, value: str) -> datetime:
        """Parse datetime from CSV string."""
        if not value:
            raise ValueError("Empty datetime value")

        # Try common formats (order matters - more specific first)
        formats = [
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",  # Format used in actual dataset
            "%Y-%m-%dT%H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M",
            "%Y-%m-%d",
        ]
        for fmt in formats:
            try:
                return datetime.strptime(value.strip(), fmt)
            except ValueError:
                continue

        raise ValueError(f"Cannot parse datetime: {value}")

    def _parse_bool(self, value: str) -> bool:
        """Parse boolean from CSV string."""
        return value.lower() in ("1", "true", "yes", "t")

    def _parse_int(self, value: str, default: int = 0) -> int:
        """Parse integer from CSV string with default."""
        if not value or value.strip() == "":
            return default
        return int(value)

    def _parse_float(self, value: str, default: float = 0.0) -> float:
        """Parse float from CSV string with default."""
        if not value or value.strip() == "":
            return default
        return float(value)

    def _parse_optional_int(self, value: str) -> int | None:
        """Parse optional integer from CSV string."""
        if not value or value.strip() == "":
            return None
        return int(value)

    def _parse_optional_datetime(self, value: str) -> datetime | None:
        """Parse optional datetime from CSV string."""
        if not value or value.strip() == "":
            return None
        return self._parse_datetime(value)

    def _load_csv(
        self,
        file_path: Path,
        row_parser: Callable[[dict[str, str], int], T | None],
        entity_name: str,
    ) -> list[T]:
        """
        Generic CSV loader with validation.

        Args:
            file_path: Path to CSV file
            row_parser: Function to parse each row
            entity_name: Name of entity type for logging

        Returns:
            List of parsed entities
        """
        entities: list[T] = []
        errors: list[str] = []

        with log_operation(logger, "data_loader", f"load_{entity_name}"):
            if not file_path.exists():
                raise DataLoadError(file_path, "File not found")

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)

                    for row_num, row in enumerate(reader, start=2):  # Start at 2 (header is 1)
                        try:
                            entity = row_parser(row, row_num)
                            if entity is not None:
                                entities.append(entity)
                        except (ValueError, ValidationError, KeyError) as e:
                            error_msg = f"Row {row_num}: {e}"
                            errors.append(error_msg)
                            logger.warning(
                                f"Skipping invalid row",
                                context=LogContext(
                                    "data_loader",
                                    f"parse_{entity_name}",
                                    extra={"row": row_num, "error": str(e)},
                                ),
                            )

            except csv.Error as e:
                raise DataLoadError(file_path, f"CSV parsing error: {e}")

        if errors:
            logger.warning(
                f"Loaded {entity_name} with {len(errors)} errors",
                context=LogContext(
                    "data_loader",
                    f"load_{entity_name}",
                    extra={"loaded": len(entities), "errors": len(errors)},
                ),
            )
        else:
            logger.info(
                f"Loaded {len(entities)} {entity_name}",
                context=LogContext(
                    "data_loader",
                    f"load_{entity_name}",
                    extra={"count": len(entities)},
                ),
            )

        return entities

    # ==========================================================================
    # Entity-specific loaders
    # ==========================================================================

    def load_users(self) -> list[User]:
        """Load users from CSV."""

        def parse_row(row: dict[str, str], row_num: int) -> User:
            return User(
                user_id=row["user_id"],
                do_not_disturb_window=row.get("do_not_disturb_window") or None,
                messages_opened_30d=self._parse_int(row.get("messages_opened_30d", "0")),
                messages_replied_30d=self._parse_int(row.get("messages_replied_30d", "0")),
                notifications_dismissed_30d=self._parse_int(
                    row.get("notifications_dismissed_30d", "0")
                ),
                messages_reported_30d=self._parse_int(
                    row.get("messages_reported_30d", "0")
                ),
            )

        return self._load_csv(self.config.paths.users_csv, parse_row, "users")

    def load_groups(self) -> list[Group]:
        """Load groups from CSV."""

        def parse_row(row: dict[str, str], row_num: int) -> Group:
            return Group(
                group_id=row["group_id"],
                group_name=row["group_name"],
                group_type=row["group_type"],
                member_count=self._parse_int(row["member_count"]),
                admin_count=self._parse_int(row["admin_count"]),
                created_at=self._parse_datetime(row["created_at"]),
                messages_30d=self._parse_int(row.get("messages_30d", "0")),
            )

        return self._load_csv(self.config.paths.groups_csv, parse_row, "groups")

    def load_group_members(self) -> list[GroupMember]:
        """Load group memberships from CSV."""

        def parse_row(row: dict[str, str], row_num: int) -> GroupMember:
            role_str = row.get("role", "member").lower()
            role = MemberRole.ADMIN if role_str == "admin" else MemberRole.MEMBER

            return GroupMember(
                group_id=row["group_id"],
                user_id=row["user_id"],
                role=role,
                joined_at=self._parse_datetime(row["joined_at"]),
                messages_sent_30d=self._parse_int(row.get("messages_sent_30d", "0")),
                messages_read_30d=self._parse_int(row.get("messages_read_30d", "0")),
                replies_sent_30d=self._parse_int(row.get("replies_sent_30d", "0")),
                notifications_dismissed_30d=self._parse_int(
                    row.get("notifications_dismissed_30d", "0")
                ),
                group_muted_by_user=self._parse_bool(
                    row.get("group_muted_by_user", "0")
                ),
            )

        return self._load_csv(
            self.config.paths.group_members_csv, parse_row, "group_members"
        )

    def load_business_accounts(self) -> list[BusinessAccount]:
        """Load business accounts from CSV."""

        def parse_row(row: dict[str, str], row_num: int) -> BusinessAccount:
            return BusinessAccount(
                business_id=row["business_id"],
                display_name=row["display_name"],
                brand_name=row["brand_name"],
                category=row.get("category", "unknown"),
                verified=self._parse_bool(row.get("verified", "0")),
                official_domain=row.get("official_domain") or None,
                domain_used_by_sender=row.get("domain_used_by_sender") or None,
                account_age_days=self._parse_int(row.get("account_age_days", "0")),
                messages_sent_30d=self._parse_int(row.get("messages_sent_30d", "0")),
                user_reports_30d=self._parse_int(row.get("user_reports_30d", "0")),
                domain_used_by_sender_age_days=self._parse_optional_int(
                    row.get("domain_used_by_sender_age_days", "")
                ),
            )

        return self._load_csv(
            self.config.paths.business_accounts_csv, parse_row, "business_accounts"
        )

    def load_user_business_history(self) -> list[UserBusinessHistory]:
        """Load user-business relationship history from CSV."""

        def parse_row(row: dict[str, str], row_num: int) -> UserBusinessHistory:
            return UserBusinessHistory(
                user_id=row["user_id"],
                business_id=row["business_id"],
                why_user_knows_account=row.get("why_user_knows_account", "unknown"),
                last_activity_at=self._parse_datetime(row["last_activity_at"]),
                allows_promotions=self._parse_bool(row.get("allows_promotions", "1")),
                promotions_opted_out_at=self._parse_optional_datetime(
                    row.get("promotions_opted_out_at", "")
                ),
                activity_count_180d=self._parse_int(
                    row.get("activity_count_180d", "0")
                ),
                messages_opened_30d=self._parse_int(
                    row.get("messages_opened_30d", "0")
                ),
                messages_dismissed_30d=self._parse_int(
                    row.get("messages_dismissed_30d", "0")
                ),
                messages_replied_30d=self._parse_int(
                    row.get("messages_replied_30d", "0")
                ),
                last_reply_at=self._parse_optional_datetime(
                    row.get("last_reply_at", "")
                ),
            )

        return self._load_csv(
            self.config.paths.user_business_history_csv,
            parse_row,
            "user_business_history",
        )

    def _parse_message_row(self, row: dict[str, str], row_num: int) -> Message:
        """Parse a message row (shared by messages and message_history)."""
        conv_type_str = row.get("conversation_type", "personal").lower()
        conv_type = ConversationType(conv_type_str)

        media_type = row.get("media_type") or None
        if media_type == "":
            media_type = None

        return Message(
            message_id=row["message_id"],
            user_id=row["user_id"],
            conversation_type=conv_type,
            group_id=row.get("group_id") or None,
            business_id=row.get("business_id") or None,
            sender_user_id=row.get("sender_user_id") or None,
            created_at=self._parse_datetime(row["created_at"]),
            message_text=row.get("message_text") or None,
            media_type=media_type,
            media_id=row.get("media_id") or None,
            forwarded_count=self._parse_int(row.get("forwarded_count", "0")),
        )

    def load_messages(self) -> list[Message]:
        """Load messages to be routed from CSV."""
        return self._load_csv(
            self.config.paths.messages_csv, self._parse_message_row, "messages"
        )

    def load_message_history(self) -> list[Message]:
        """Load historical messages from CSV."""
        return self._load_csv(
            self.config.paths.message_history_csv,
            self._parse_message_row,
            "message_history",
        )

    def load_message_events(self) -> list[MessageEvent]:
        """Load message events from CSV."""

        def parse_row(row: dict[str, str], row_num: int) -> MessageEvent:
            return MessageEvent(
                user_id=row["user_id"],
                message_id=row["message_id"],
                message_opened=self._parse_bool(row.get("message_opened", "0")),
                message_replied=self._parse_bool(row.get("message_replied", "0")),
                reaction_time_minutes=self._parse_optional_int(
                    row.get("reaction_time_minutes", "")
                ),
                notification_dismissed=self._parse_bool(
                    row.get("notification_dismissed", "0")
                ),
                muted_after_message=self._parse_bool(
                    row.get("muted_after_message", "0")
                ),
                message_reported=self._parse_bool(row.get("message_reported", "0")),
            )

        return self._load_csv(
            self.config.paths.message_events_csv, parse_row, "message_events"
        )

    def load_daily_notification_summary(self) -> list[DailyNotificationSummary]:
        """Load daily notification summaries from CSV."""

        def parse_row(row: dict[str, str], row_num: int) -> DailyNotificationSummary:
            return DailyNotificationSummary(
                user_id=row["user_id"],
                date=self._parse_datetime(row["date"]),
                notifications_sent=self._parse_int(row.get("notifications_sent", "0")),
                notifications_dismissed=self._parse_int(
                    row.get("notifications_dismissed", "0")
                ),
            )

        return self._load_csv(
            self.config.paths.daily_notification_summary_csv,
            parse_row,
            "daily_notification_summary",
        )

    def load_images(self) -> list[ImageMetadata]:
        """Load image metadata from CSV."""

        def parse_row(row: dict[str, str], row_num: int) -> ImageMetadata:
            return ImageMetadata(
                image_id=row["image_id"],
                file_path=row["file_path"],
            )

        return self._load_csv(self.config.paths.images_csv, parse_row, "images")

    def load_voice_notes(self) -> list[VoiceNoteMetadata]:
        """Load voice note metadata from CSV."""

        def parse_row(row: dict[str, str], row_num: int) -> VoiceNoteMetadata:
            return VoiceNoteMetadata(
                voice_note_id=row["voice_note_id"],
                file_path=row["file_path"],
            )

        return self._load_csv(
            self.config.paths.voice_notes_csv, parse_row, "voice_notes"
        )

    def load_sample_messages(self) -> list[SampleMessage]:
        """Load sample messages with ground truth for validation."""

        def parse_row(row: dict[str, str], row_num: int) -> SampleMessage:
            return SampleMessage(
                message_id=row["message_id"],
                action=row.get("action") or None,
                message_type=row.get("message_type") or None,
                reason=row.get("reason") or None,
                confidence=self._parse_float(row.get("confidence", "")) or None,
                evidence_message_ids=row.get("evidence_message_ids") or None,
            )

        return self._load_csv(
            self.config.paths.sample_messages_csv, parse_row, "sample_messages"
        )

    # ==========================================================================
    # Graph building
    # ==========================================================================

    def build_graph(
        self,
        users: list[User],
        groups: list[Group],
        group_members: list[GroupMember],
        businesses: list[BusinessAccount],
        user_business_history: list[UserBusinessHistory],
        messages: list[Message],
        message_history: list[Message],
        message_events: list[MessageEvent],
        daily_summaries: list[DailyNotificationSummary],
        images: list[ImageMetadata],
        voice_notes: list[VoiceNoteMetadata],
    ) -> EntityGraph:
        """
        Build the entity relationship graph from loaded data.

        Args:
            All loaded entity lists

        Returns:
            Populated EntityGraph
        """
        with log_operation(logger, "data_loader", "build_graph"):
            graph = EntityGraph()

            # Add entities
            for user in users:
                graph.add_user(user)

            for group in groups:
                graph.add_group(group)

            for business in businesses:
                graph.add_business(business)

            for member in group_members:
                graph.add_group_member(member)

            for history in user_business_history:
                graph.add_user_business_history(history)

            for message in messages:
                graph.add_message(message, is_historical=False)

            for message in message_history:
                graph.add_message(message, is_historical=True)

            for event in message_events:
                graph.add_message_event(event)

            for summary in daily_summaries:
                graph.add_daily_summary(summary)

            for image in images:
                graph.add_image(image)

            for voice_note in voice_notes:
                graph.add_voice_note(voice_note)

            # Log statistics
            stats = graph.get_stats()
            logger.info(
                "Graph built successfully",
                context=LogContext(
                    "data_loader", "build_graph", extra={"stats": stats}
                ),
            )

            return graph

    # ==========================================================================
    # Main loading entry point
    # ==========================================================================

    def load_all(self) -> EntityGraph:
        """
        Load all datasets and build the entity graph.

        Returns:
            Fully populated EntityGraph

        Raises:
            DataLoadError: If critical files cannot be loaded
        """
        with log_operation(logger, "data_loader", "load_all"):
            # Load all entities
            users = self.load_users()
            groups = self.load_groups()
            group_members = self.load_group_members()
            businesses = self.load_business_accounts()
            user_business_history = self.load_user_business_history()
            messages = self.load_messages()
            message_history = self.load_message_history()
            message_events = self.load_message_events()
            daily_summaries = self.load_daily_notification_summary()
            images = self.load_images()
            voice_notes = self.load_voice_notes()

            # Build and return graph
            self.graph = self.build_graph(
                users=users,
                groups=groups,
                group_members=group_members,
                businesses=businesses,
                user_business_history=user_business_history,
                messages=messages,
                message_history=message_history,
                message_events=message_events,
                daily_summaries=daily_summaries,
                images=images,
                voice_notes=voice_notes,
            )

            return self.graph

    def validate_graph(self) -> list[str]:
        """
        Validate the loaded graph for consistency.

        Returns:
            List of validation warnings/errors
        """
        issues: list[str] = []

        with log_operation(logger, "data_loader", "validate_graph"):
            # Check messages reference valid users
            for msg in self.graph.messages.all():
                if not self.graph.get_user(msg.user_id):
                    issues.append(f"Message {msg.message_id} references unknown user {msg.user_id}")

                if msg.group_id and not self.graph.get_group(msg.group_id):
                    issues.append(
                        f"Message {msg.message_id} references unknown group {msg.group_id}"
                    )

                if msg.business_id and not self.graph.get_business(msg.business_id):
                    issues.append(
                        f"Message {msg.message_id} references unknown business {msg.business_id}"
                    )

                # Check media references
                if msg.media_type == "image" and msg.media_id:
                    if not self.graph.get_image(msg.media_id):
                        issues.append(
                            f"Message {msg.message_id} references unknown image {msg.media_id}"
                        )

                if msg.media_type == "voice" and msg.media_id:
                    if not self.graph.get_voice_note(msg.media_id):
                        issues.append(
                            f"Message {msg.message_id} references unknown voice note {msg.media_id}"
                        )

            # Check group members reference valid groups/users
            for group_id, members in self.graph.group_members_by_group.items():
                if not self.graph.get_group(group_id):
                    issues.append(f"Group members reference unknown group {group_id}")

                for member in members:
                    if not self.graph.get_user(member.user_id):
                        issues.append(
                            f"Group member references unknown user {member.user_id}"
                        )

            # Check suspicious businesses
            suspicious = self.graph.get_suspicious_businesses()
            if suspicious:
                logger.warning(
                    f"Found {len(suspicious)} suspicious businesses",
                    context=LogContext(
                        "data_loader",
                        "validate_graph",
                        extra={
                            "suspicious_ids": [b.business_id for b in suspicious[:5]]
                        },
                    ),
                )

        if issues:
            logger.warning(
                f"Graph validation found {len(issues)} issues",
                context=LogContext(
                    "data_loader", "validate_graph", extra={"issue_count": len(issues)}
                ),
            )
        else:
            logger.info("Graph validation passed with no issues")

        return issues


def load_dataset(config: Config | None = None) -> EntityGraph:
    """
    Convenience function to load the entire dataset.

    Args:
        config: Optional configuration override

    Returns:
        Populated EntityGraph
    """
    loader = DatasetLoader(config)
    graph = loader.load_all()
    loader.validate_graph()
    return graph
