"""
Context Agent

Builds complete context for routing decisions including user context,
group context, business relationships, and extracted features.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from code.models.context import (
    ContextFeatures,
    GroupContext,
    MessageContext,
    SenderContext,
    UserContext,
)
from code.models.entities import (
    BusinessAccount,
    Group,
    GroupMember,
    Message,
    MessageEvent,
    User,
)
from code.models.graph import EntityGraph
from code.utils.logging import LogContext, get_logger, log_operation

logger = get_logger("context_agent")


@dataclass
class ContextCacheEntry:
    """Cache entry for user context."""

    user_context: UserContext
    timestamp: datetime
    ttl_seconds: float = 300.0  # 5 minutes default

    @property
    def is_expired(self) -> bool:
        """Check if cache entry has expired."""
        age = (datetime.now() - self.timestamp).total_seconds()
        return age > self.ttl_seconds


@dataclass
class ContextCache:
    """LRU cache for user contexts."""

    _cache: dict[str, ContextCacheEntry] = field(default_factory=dict)
    max_size: int = 100
    ttl_seconds: float = 300.0

    def get(self, user_id: str) -> Optional[UserContext]:
        """Get cached user context if valid."""
        entry = self._cache.get(user_id)
        if entry and not entry.is_expired:
            return entry.user_context
        if entry:
            del self._cache[user_id]
        return None

    def set(self, user_id: str, context: UserContext) -> None:
        """Cache user context."""
        if len(self._cache) >= self.max_size:
            self._evict_oldest()
        self._cache[user_id] = ContextCacheEntry(
            user_context=context,
            timestamp=datetime.now(),
            ttl_seconds=self.ttl_seconds,
        )

    def _evict_oldest(self) -> None:
        """Evict oldest cache entry."""
        if not self._cache:
            return
        oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k].timestamp)
        del self._cache[oldest_key]

    def invalidate(self, user_id: str) -> None:
        """Invalidate cache for a user."""
        self._cache.pop(user_id, None)

    def clear(self) -> None:
        """Clear entire cache."""
        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)


class ContextAgent:
    """
    Agent for building complete context for routing decisions.

    Provides:
    - User context with preferences and history
    - Group context with membership info
    - Business relationship context
    - Sender trust scoring
    - Feature extraction for ML models
    - Context caching for performance
    """

    def __init__(
        self,
        graph: EntityGraph,
        enable_cache: bool = True,
        cache_ttl_seconds: float = 300.0,
    ):
        """
        Initialize the Context Agent.

        Args:
            graph: Entity relationship graph
            enable_cache: Whether to cache user contexts
            cache_ttl_seconds: Cache TTL in seconds
        """
        self._graph = graph
        self._cache = ContextCache(ttl_seconds=cache_ttl_seconds) if enable_cache else None
        logger.info(
            "Context Agent initialized",
            context=LogContext(
                "context_agent",
                "init",
                extra={"cache_enabled": enable_cache},
            ),
        )

    def build_context(self, message: Message) -> MessageContext:
        """
        Build complete context for a message.

        Args:
            message: Message to build context for

        Returns:
            MessageContext with all relevant context
        """
        with log_operation(logger, "context_agent", "build_context"):
            start_time = time.perf_counter()

            # Build user context (may be cached)
            user_context = self._get_user_context(message.user_id)

            # Build sender context
            sender_context = self._build_sender_context(message, user_context)

            # Build group context if applicable
            group_context = None
            if message.group_id:
                group_context = self._build_group_context(
                    message.group_id,
                    message.user_id,
                    message.sender_user_id,
                )

            # Extract features
            features = self._extract_features(
                message, user_context, sender_context, group_context
            )

            context = MessageContext(
                message=message,
                user_context=user_context,
                sender_context=sender_context,
                group_context=group_context,
                features=features,
            )

            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.debug(
                f"Built context for message {message.message_id}",
                context=LogContext(
                    "context_agent",
                    "build_context",
                    extra={
                        "user_id": message.user_id,
                        "elapsed_ms": elapsed_ms,
                        "has_group": group_context is not None,
                    },
                ),
            )

            return context

    def get_user_context(self, user_id: str) -> UserContext:
        """
        Get user context (public method).

        Args:
            user_id: User ID

        Returns:
            UserContext for the user
        """
        return self._get_user_context(user_id)

    def _get_user_context(self, user_id: str) -> UserContext:
        """Get or build user context with caching."""
        # Check cache
        if self._cache is not None:
            cached = self._cache.get(user_id)
            if cached:
                logger.debug(f"Cache hit for user {user_id}")
                return cached

        # Build fresh context
        context = self._build_user_context(user_id)

        # Cache it
        if self._cache is not None:
            self._cache.set(user_id, context)

        return context

    def _build_user_context(self, user_id: str) -> UserContext:
        """Build complete user context from graph."""
        user = self._graph.get_user(user_id)
        if not user:
            # Create minimal context for unknown user
            user = User(user_id=user_id)

        group_memberships = self._graph.get_user_groups(user_id)
        business_relationships = self._graph.get_user_business_relationships(user_id)
        recent_notifications = self._graph.get_user_daily_summaries(user_id)
        message_history = self._graph.get_user_historical_messages(user_id)
        message_events = self._graph.get_user_message_events(user_id)

        return UserContext(
            user=user,
            group_memberships=group_memberships,
            business_relationships=business_relationships,
            recent_notifications=recent_notifications,
            message_history=message_history,
            message_events=message_events,
        )

    def _build_sender_context(
        self,
        message: Message,
        user_context: UserContext,
    ) -> SenderContext:
        """Build sender context."""
        sender_user_id = message.sender_user_id
        sender_user = self._graph.get_user(sender_user_id) if sender_user_id else None

        is_business = message.business_id is not None
        business_account = None
        relationship = None

        if is_business and message.business_id:
            business_account = self._graph.get_business(message.business_id)
            relationship = user_context.get_business_relationship(message.business_id)

        # Count messages from sender in last 30 days
        messages_30d = self._count_sender_messages_30d(
            sender_user_id, message.user_id
        )

        return SenderContext(
            sender_user_id=sender_user_id,
            sender_user=sender_user,
            is_business=is_business,
            business_account=business_account,
            relationship_with_user=relationship,
            messages_to_user_30d=messages_30d,
        )

    def _build_group_context(
        self,
        group_id: str,
        user_id: str,
        sender_user_id: Optional[str],
    ) -> GroupContext:
        """Build group context."""
        group = self._graph.get_group(group_id)
        user_membership = self._graph.get_user_group_membership(user_id, group_id)
        sender_membership = None
        if sender_user_id:
            sender_membership = self._graph.get_user_group_membership(
                sender_user_id, group_id
            )

        # Count members
        members = self._graph.get_group_members(group_id)
        total_members = len(members)

        # Estimate active members (simplified)
        active_members = sum(1 for m in members if not m.group_muted_by_user)

        return GroupContext(
            group=group,
            user_membership=user_membership,
            sender_membership=sender_membership,
            total_members=total_members,
            active_members_30d=active_members,
        )

    def _extract_features(
        self,
        message: Message,
        user_context: UserContext,
        sender_context: SenderContext,
        group_context: Optional[GroupContext],
    ) -> ContextFeatures:
        """Extract all features for routing decision."""
        # Relationship features
        relationship_strength = self._calc_relationship_strength(
            user_context, sender_context
        )
        interaction_frequency = self._calc_interaction_frequency(
            user_context, sender_context
        )
        last_interaction_days = self._calc_last_interaction_days(
            user_context, sender_context
        )
        reply_probability = self._calc_reply_probability(user_context, sender_context)

        # Engagement features
        engagement_score = self._calc_engagement_score(user_context, sender_context)
        business_affinity = self._calc_business_affinity(user_context, sender_context)

        # Importance features
        group_importance = self._calc_group_importance(user_context, group_context)
        sender_importance = self._calc_sender_importance(
            user_context, sender_context, group_context
        )

        # History features
        urgency_history = self._calc_urgency_history(user_context, sender_context)
        notification_load = self._calc_notification_load(user_context)
        dismissal_rate = user_context.average_dismissal_rate

        # Sender trust
        sender_trust = sender_context.trust_score

        # Compute action scores
        notify_score, digest_score, mute_score = self._calc_action_scores(
            relationship_strength=relationship_strength,
            sender_importance=sender_importance,
            engagement_score=engagement_score,
            notification_load=notification_load,
            dismissal_rate=dismissal_rate,
            sender_trust=sender_trust,
            group_context=group_context,
        )

        return ContextFeatures(
            relationship_strength=relationship_strength,
            interaction_frequency=interaction_frequency,
            last_interaction_days=last_interaction_days,
            reply_probability=reply_probability,
            engagement_score=engagement_score,
            business_affinity=business_affinity,
            group_importance=group_importance,
            sender_importance=sender_importance,
            urgency_history=urgency_history,
            notification_load=notification_load,
            dismissal_rate=dismissal_rate,
            sender_trust_score=sender_trust,
            notify_score=notify_score,
            digest_score=digest_score,
            mute_score=mute_score,
        )

    def _count_sender_messages_30d(
        self,
        sender_user_id: Optional[str],
        user_id: str,
    ) -> int:
        """Count messages from sender to user in last 30 days."""
        if not sender_user_id:
            return 0

        cutoff = datetime.now() - timedelta(days=30)
        messages = self._graph.get_user_historical_messages(user_id)
        count = sum(
            1
            for m in messages
            if m.sender_user_id == sender_user_id and m.created_at >= cutoff
        )
        return count

    def _calc_relationship_strength(
        self,
        user_context: UserContext,
        sender_context: SenderContext,
    ) -> float:
        """Calculate relationship strength between user and sender."""
        if sender_context.is_business:
            # Business relationship strength based on interaction history
            rel = sender_context.relationship_with_user
            if rel:
                # Use activity count and message interactions
                interactions = rel.messages_opened_30d + rel.messages_replied_30d
                activity = rel.activity_count_180d
                return min(1.0, (interactions + activity / 6.0) / 50.0)
            return 0.0

        # Personal relationship - based on mutual interaction
        sender_id = sender_context.sender_user_id
        if not sender_id:
            return 0.0

        # Check reply history
        events = user_context.message_events
        sender_messages = [
            e for e in events
            if self._get_message_sender(e.message_id) == sender_id
        ]
        if not sender_messages:
            return 0.2  # Weak default relationship

        replied_count = sum(1 for e in sender_messages if e.message_replied)
        if len(sender_messages) > 0:
            reply_rate = replied_count / len(sender_messages)
            return min(1.0, 0.2 + reply_rate * 0.8)

        return 0.2

    def _calc_interaction_frequency(
        self,
        user_context: UserContext,
        sender_context: SenderContext,
    ) -> float:
        """Calculate interaction frequency (messages per day)."""
        messages_30d = sender_context.messages_to_user_30d
        return messages_30d / 30.0

    def _calc_last_interaction_days(
        self,
        user_context: UserContext,
        sender_context: SenderContext,
    ) -> Optional[float]:
        """Calculate days since last interaction."""
        sender_id = sender_context.sender_user_id
        if not sender_id:
            return None

        messages = user_context.message_history
        sender_messages = [m for m in messages if m.sender_user_id == sender_id]
        if not sender_messages:
            return None

        latest = max(m.created_at for m in sender_messages)
        days = (datetime.now() - latest).total_seconds() / 86400.0
        return days

    def _calc_reply_probability(
        self,
        user_context: UserContext,
        sender_context: SenderContext,
    ) -> float:
        """Estimate probability that user will reply."""
        sender_id = sender_context.sender_user_id
        if not sender_id:
            return 0.3  # Low for unknown senders

        # Check historical reply rate to this sender
        events = user_context.message_events
        sender_events = [
            e for e in events
            if self._get_message_sender(e.message_id) == sender_id
        ]

        if not sender_events:
            return 0.5  # Neutral for first-time sender

        replied = sum(1 for e in sender_events if e.message_replied)
        return replied / len(sender_events)

    def _calc_engagement_score(
        self,
        user_context: UserContext,
        sender_context: SenderContext,
    ) -> float:
        """Calculate user engagement with sender."""
        sender_id = sender_context.sender_user_id
        if not sender_id:
            return 0.0

        events = user_context.message_events
        sender_events = [
            e for e in events
            if self._get_message_sender(e.message_id) == sender_id
        ]

        if not sender_events:
            return 0.5

        # Calculate engagement based on read, reply, and dismiss patterns
        read_count = sum(1 for e in sender_events if e.message_opened)
        reply_count = sum(1 for e in sender_events if e.message_replied)
        dismiss_count = sum(1 for e in sender_events if e.notification_dismissed)

        total = len(sender_events)
        read_rate = read_count / total
        reply_rate = reply_count / total
        dismiss_rate = dismiss_count / total

        # Engagement = read + reply bonus - dismiss penalty
        engagement = read_rate * 0.5 + reply_rate * 0.5 - dismiss_rate * 0.3
        return max(0.0, min(1.0, engagement))

    def _calc_business_affinity(
        self,
        user_context: UserContext,
        sender_context: SenderContext,
    ) -> float:
        """Calculate user affinity for business sender."""
        if not sender_context.is_business:
            return 0.0

        rel = sender_context.relationship_with_user
        if not rel:
            return 0.2  # Low default affinity

        # Check for opt-out
        if rel.has_opted_out:
            return 0.0

        # Calculate based on interaction patterns using available fields
        opened = rel.messages_opened_30d
        replied = rel.messages_replied_30d
        dismissed = rel.messages_dismissed_30d
        activity = rel.activity_count_180d

        total_interactions = opened + dismissed
        if total_interactions == 0:
            return 0.2

        # Engagement rate based on opened vs dismissed
        open_rate = opened / total_interactions
        # Reply signal indicates high affinity
        reply_signal = min(1.0, replied / max(1, opened))
        # Activity count indicates ongoing relationship
        activity_signal = min(1.0, activity / 20.0)

        affinity = 0.2 + open_rate * 0.3 + reply_signal * 0.3 + activity_signal * 0.2
        return min(1.0, affinity)

    def _calc_group_importance(
        self,
        user_context: UserContext,
        group_context: Optional[GroupContext],
    ) -> float:
        """Calculate importance of group to user."""
        if not group_context or not group_context.group:
            return 0.5  # Neutral for non-group messages

        # Check if muted
        if group_context.is_muted_by_user:
            return 0.1

        # Check if admin
        if group_context.is_user_admin:
            return 0.9

        # Check participation based on activity
        membership = group_context.user_membership
        if membership:
            # Calculate participation from messages_sent and replies
            sent = membership.messages_sent_30d
            replies = membership.replies_sent_30d
            activity = min(1.0, (sent + replies) / 50.0)  # Normalize to 0-1
            return 0.3 + activity * 0.6

        return 0.5

    def _calc_sender_importance(
        self,
        user_context: UserContext,
        sender_context: SenderContext,
        group_context: Optional[GroupContext],
    ) -> float:
        """Calculate importance of sender to user."""
        # Business sender importance
        if sender_context.is_business:
            affinity = self._calc_business_affinity(user_context, sender_context)
            trust = sender_context.trust_score
            return (affinity + trust) / 2

        # Group admin importance
        if group_context and group_context.is_sender_admin:
            return 0.8

        # Personal sender importance based on relationship
        return self._calc_relationship_strength(user_context, sender_context)

    def _calc_urgency_history(
        self,
        user_context: UserContext,
        sender_context: SenderContext,
    ) -> float:
        """Calculate historical urgency from sender."""
        sender_id = sender_context.sender_user_id
        if not sender_id:
            return 0.0

        # Check for urgent messages in history
        messages = user_context.message_history
        sender_messages = [m for m in messages if m.sender_user_id == sender_id]

        if not sender_messages:
            return 0.0

        # Check events for quick responses (indicates urgency)
        events = user_context.message_events
        sender_events = [
            e for e in events
            if self._get_message_sender(e.message_id) == sender_id
        ]

        if not sender_events:
            return 0.0

        # Quick reads indicate urgency (less than 2 minutes)
        quick_reads = sum(
            1 for e in sender_events
            if e.message_opened and e.reaction_time_minutes is not None
            and e.reaction_time_minutes < 2
        )

        return min(1.0, quick_reads / len(sender_events))

    def _calc_notification_load(self, user_context: UserContext) -> float:
        """Calculate current notification load."""
        summaries = user_context.recent_notifications
        if not summaries:
            return 0.0

        # Sum recent notifications
        recent = summaries[-7:] if len(summaries) >= 7 else summaries
        total = sum(s.notifications_sent for s in recent)
        avg_daily = total / len(recent)

        # Normalize: 0 = none, 1 = heavily loaded (>20/day)
        return min(1.0, avg_daily / 20.0)

    def _calc_action_scores(
        self,
        relationship_strength: float,
        sender_importance: float,
        engagement_score: float,
        notification_load: float,
        dismissal_rate: float,
        sender_trust: float,
        group_context: Optional[GroupContext],
    ) -> tuple[float, float, float]:
        """Calculate scores for notify/digest/mute actions."""
        # Notify score: high for important, engaged, trusted senders
        notify_base = (
            relationship_strength * 0.25
            + sender_importance * 0.25
            + engagement_score * 0.2
            + sender_trust * 0.3
        )
        # Reduce notify if overloaded
        notify_penalty = notification_load * 0.3
        notify_score = max(0.0, min(1.0, notify_base - notify_penalty))

        # Mute score: high for muted groups, opted-out businesses, low trust
        mute_base = 0.0
        if group_context and group_context.is_muted_by_user:
            mute_base = 0.9
        mute_base += (1.0 - sender_trust) * 0.3
        mute_base += dismissal_rate * 0.2
        mute_score = max(0.0, min(1.0, mute_base))

        # Digest score: remainder, balanced option
        digest_score = max(0.0, min(1.0, 1.0 - notify_score - mute_score + 0.3))

        # Normalize so they sum to ~1
        total = notify_score + digest_score + mute_score
        if total > 0:
            notify_score /= total
            digest_score /= total
            mute_score /= total

        return notify_score, digest_score, mute_score

    def _get_message_sender(self, message_id: str) -> Optional[str]:
        """Get sender of a message by ID."""
        msg = self._graph.get_message(message_id)
        return msg.sender_user_id if msg else None

    def invalidate_user_cache(self, user_id: str) -> None:
        """Invalidate cached context for a user."""
        if self._cache:
            self._cache.invalidate(user_id)

    def clear_cache(self) -> None:
        """Clear entire context cache."""
        if self._cache:
            self._cache.clear()
            logger.info("Context cache cleared")


# Module-level singleton
_default_agent: Optional[ContextAgent] = None


def get_context_agent(graph: EntityGraph) -> ContextAgent:
    """Get or create context agent singleton."""
    global _default_agent
    if _default_agent is None:
        _default_agent = ContextAgent(graph)
    return _default_agent
