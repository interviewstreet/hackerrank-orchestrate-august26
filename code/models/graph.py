"""
Entity Relationship Graph

Provides a graph-based representation of relationships between
entities for efficient lookups and traversals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, Iterator, Optional, TypeVar

from code.models.entities import (
    BusinessAccount,
    DailyNotificationSummary,
    Group,
    GroupMember,
    ImageMetadata,
    Message,
    MessageEvent,
    User,
    UserBusinessHistory,
    VoiceNoteMetadata,
)

T = TypeVar("T")


@dataclass
class Index(Generic[T]):
    """
    Generic index for fast entity lookups.

    Supports single-key and multi-key indexing.
    """

    _by_primary: dict[str, T] = field(default_factory=dict)
    _by_secondary: dict[str, list[T]] = field(default_factory=dict)

    def add(self, key: str, entity: T, secondary_keys: list[str] | None = None) -> None:
        """Add entity with primary key and optional secondary keys."""
        self._by_primary[key] = entity
        if secondary_keys:
            for sec_key in secondary_keys:
                if sec_key not in self._by_secondary:
                    self._by_secondary[sec_key] = []
                self._by_secondary[sec_key].append(entity)

    def get(self, key: str) -> Optional[T]:
        """Get entity by primary key."""
        return self._by_primary.get(key)

    def get_many(self, secondary_key: str) -> list[T]:
        """Get entities by secondary key."""
        return self._by_secondary.get(secondary_key, [])

    def all(self) -> list[T]:
        """Get all entities."""
        return list(self._by_primary.values())

    def keys(self) -> Iterator[str]:
        """Iterate over primary keys."""
        return iter(self._by_primary.keys())

    def __len__(self) -> int:
        return len(self._by_primary)

    def __contains__(self, key: str) -> bool:
        return key in self._by_primary


@dataclass
class EntityGraph:
    """
    Graph representation of all entity relationships.

    Provides efficient lookups for:
    - Users by ID
    - Groups by ID
    - Business accounts by ID
    - Messages by ID, user, group, business, sender
    - Group members by group or user
    - User-business relationships
    - Message events by message or user
    - Media by ID
    """

    # Primary indexes
    users: Index[User] = field(default_factory=Index)
    groups: Index[Group] = field(default_factory=Index)
    businesses: Index[BusinessAccount] = field(default_factory=Index)
    messages: Index[Message] = field(default_factory=Index)
    historical_messages: Index[Message] = field(default_factory=Index)
    images: Index[ImageMetadata] = field(default_factory=Index)
    voice_notes: Index[VoiceNoteMetadata] = field(default_factory=Index)

    # Relationship indexes
    group_members_by_group: dict[str, list[GroupMember]] = field(default_factory=dict)
    group_members_by_user: dict[str, list[GroupMember]] = field(default_factory=dict)
    user_business_history_by_user: dict[str, list[UserBusinessHistory]] = field(
        default_factory=dict
    )
    user_business_history_by_business: dict[str, list[UserBusinessHistory]] = field(
        default_factory=dict
    )
    message_events_by_message: dict[str, MessageEvent] = field(default_factory=dict)
    message_events_by_user: dict[str, list[MessageEvent]] = field(default_factory=dict)
    daily_summaries_by_user: dict[str, list[DailyNotificationSummary]] = field(
        default_factory=dict
    )

    # Message relationship indexes
    messages_by_user: dict[str, list[Message]] = field(default_factory=dict)
    messages_by_group: dict[str, list[Message]] = field(default_factory=dict)
    messages_by_business: dict[str, list[Message]] = field(default_factory=dict)
    messages_by_sender: dict[str, list[Message]] = field(default_factory=dict)
    historical_messages_by_user: dict[str, list[Message]] = field(default_factory=dict)
    historical_messages_by_sender: dict[str, list[Message]] = field(default_factory=dict)

    # ==========================================================================
    # Add methods
    # ==========================================================================

    def add_user(self, user: User) -> None:
        """Add a user to the graph."""
        self.users.add(user.user_id, user)

    def add_group(self, group: Group) -> None:
        """Add a group to the graph."""
        self.groups.add(group.group_id, group)

    def add_business(self, business: BusinessAccount) -> None:
        """Add a business account to the graph."""
        self.businesses.add(business.business_id, business)

    def add_group_member(self, member: GroupMember) -> None:
        """Add a group membership relationship."""
        if member.group_id not in self.group_members_by_group:
            self.group_members_by_group[member.group_id] = []
        self.group_members_by_group[member.group_id].append(member)

        if member.user_id not in self.group_members_by_user:
            self.group_members_by_user[member.user_id] = []
        self.group_members_by_user[member.user_id].append(member)

    def add_user_business_history(self, history: UserBusinessHistory) -> None:
        """Add a user-business relationship."""
        if history.user_id not in self.user_business_history_by_user:
            self.user_business_history_by_user[history.user_id] = []
        self.user_business_history_by_user[history.user_id].append(history)

        if history.business_id not in self.user_business_history_by_business:
            self.user_business_history_by_business[history.business_id] = []
        self.user_business_history_by_business[history.business_id].append(history)

    def add_message(self, message: Message, is_historical: bool = False) -> None:
        """Add a message to the graph."""
        index = self.historical_messages if is_historical else self.messages
        by_user = self.historical_messages_by_user if is_historical else self.messages_by_user
        by_sender = self.historical_messages_by_sender if is_historical else self.messages_by_sender

        index.add(message.message_id, message)

        # Index by user
        if message.user_id not in by_user:
            by_user[message.user_id] = []
        by_user[message.user_id].append(message)

        # Index by sender (for non-historical)
        if not is_historical and message.sender_user_id:
            if message.sender_user_id not in by_sender:
                by_sender[message.sender_user_id] = []
            by_sender[message.sender_user_id].append(message)

        # Index by group
        if message.group_id:
            target = self.messages_by_group
            if message.group_id not in target:
                target[message.group_id] = []
            target[message.group_id].append(message)

        # Index by business
        if message.business_id:
            target = self.messages_by_business
            if message.business_id not in target:
                target[message.business_id] = []
            target[message.business_id].append(message)

    def add_message_event(self, event: MessageEvent) -> None:
        """Add a message event to the graph."""
        self.message_events_by_message[event.message_id] = event

        if event.user_id not in self.message_events_by_user:
            self.message_events_by_user[event.user_id] = []
        self.message_events_by_user[event.user_id].append(event)

    def add_daily_summary(self, summary: DailyNotificationSummary) -> None:
        """Add a daily notification summary."""
        if summary.user_id not in self.daily_summaries_by_user:
            self.daily_summaries_by_user[summary.user_id] = []
        self.daily_summaries_by_user[summary.user_id].append(summary)

    def add_image(self, image: ImageMetadata) -> None:
        """Add image metadata."""
        self.images.add(image.image_id, image)

    def add_voice_note(self, voice_note: VoiceNoteMetadata) -> None:
        """Add voice note metadata."""
        self.voice_notes.add(voice_note.voice_note_id, voice_note)

    # ==========================================================================
    # Query methods
    # ==========================================================================

    def get_user(self, user_id: str) -> Optional[User]:
        """Get user by ID."""
        return self.users.get(user_id)

    def get_group(self, group_id: str) -> Optional[Group]:
        """Get group by ID."""
        return self.groups.get(group_id)

    def get_business(self, business_id: str) -> Optional[BusinessAccount]:
        """Get business by ID."""
        return self.businesses.get(business_id)

    def get_message(self, message_id: str) -> Optional[Message]:
        """Get message by ID (checks current then historical)."""
        msg = self.messages.get(message_id)
        if msg:
            return msg
        return self.historical_messages.get(message_id)

    def get_group_members(self, group_id: str) -> list[GroupMember]:
        """Get all members of a group."""
        return self.group_members_by_group.get(group_id, [])

    def get_user_groups(self, user_id: str) -> list[GroupMember]:
        """Get all group memberships for a user."""
        return self.group_members_by_user.get(user_id, [])

    def get_user_group_membership(
        self, user_id: str, group_id: str
    ) -> Optional[GroupMember]:
        """Get a specific user's membership in a group."""
        memberships = self.group_members_by_user.get(user_id, [])
        for m in memberships:
            if m.group_id == group_id:
                return m
        return None

    def get_user_business_relationships(
        self, user_id: str
    ) -> list[UserBusinessHistory]:
        """Get all business relationships for a user."""
        return self.user_business_history_by_user.get(user_id, [])

    def get_user_business_relationship(
        self, user_id: str, business_id: str
    ) -> Optional[UserBusinessHistory]:
        """Get a specific user-business relationship."""
        relationships = self.user_business_history_by_user.get(user_id, [])
        for r in relationships:
            if r.business_id == business_id:
                return r
        return None

    def get_message_event(self, message_id: str) -> Optional[MessageEvent]:
        """Get message event by message ID."""
        return self.message_events_by_message.get(message_id)

    def get_user_message_events(self, user_id: str) -> list[MessageEvent]:
        """Get all message events for a user."""
        return self.message_events_by_user.get(user_id, [])

    def get_user_daily_summaries(
        self, user_id: str
    ) -> list[DailyNotificationSummary]:
        """Get daily notification summaries for a user."""
        return self.daily_summaries_by_user.get(user_id, [])

    def get_user_messages(self, user_id: str) -> list[Message]:
        """Get all messages for a user (current batch)."""
        return self.messages_by_user.get(user_id, [])

    def get_user_historical_messages(self, user_id: str) -> list[Message]:
        """Get historical messages for a user."""
        return self.historical_messages_by_user.get(user_id, [])

    def get_group_messages(self, group_id: str) -> list[Message]:
        """Get all messages for a group."""
        return self.messages_by_group.get(group_id, [])

    def get_business_messages(self, business_id: str) -> list[Message]:
        """Get all messages from a business."""
        return self.messages_by_business.get(business_id, [])

    def get_sender_messages(self, sender_user_id: str) -> list[Message]:
        """Get all messages from a sender."""
        return self.messages_by_sender.get(sender_user_id, [])

    def get_image(self, image_id: str) -> Optional[ImageMetadata]:
        """Get image metadata by ID."""
        return self.images.get(image_id)

    def get_voice_note(self, voice_note_id: str) -> Optional[VoiceNoteMetadata]:
        """Get voice note metadata by ID."""
        return self.voice_notes.get(voice_note_id)

    # ==========================================================================
    # Aggregate queries
    # ==========================================================================

    def get_suspicious_businesses(self) -> list[BusinessAccount]:
        """Get all businesses with suspicious indicators."""
        return [b for b in self.businesses.all() if b.is_suspicious]

    def get_heavily_forwarded_messages(self, min_forwards: int = 5) -> list[Message]:
        """Get messages with high forward count."""
        return [
            m for m in self.messages.all() if m.forwarded_count >= min_forwards
        ]

    def get_user_reported_messages(self, user_id: str) -> list[Message]:
        """Get messages reported by a user."""
        events = self.message_events_by_user.get(user_id, [])
        reported_ids = {e.message_id for e in events if e.message_reported}
        return [
            m
            for m in self.historical_messages.all()
            if m.message_id in reported_ids
        ]

    # ==========================================================================
    # Statistics
    # ==========================================================================

    def get_stats(self) -> dict[str, int]:
        """Get statistics about the graph."""
        return {
            "users": len(self.users),
            "groups": len(self.groups),
            "businesses": len(self.businesses),
            "messages": len(self.messages),
            "historical_messages": len(self.historical_messages),
            "group_memberships": sum(
                len(v) for v in self.group_members_by_group.values()
            ),
            "user_business_relationships": sum(
                len(v) for v in self.user_business_history_by_user.values()
            ),
            "message_events": len(self.message_events_by_message),
            "daily_summaries": sum(
                len(v) for v in self.daily_summaries_by_user.values()
            ),
            "images": len(self.images),
            "voice_notes": len(self.voice_notes),
        }
