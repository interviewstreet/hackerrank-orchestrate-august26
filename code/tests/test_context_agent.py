"""
Unit Tests for Context Agent

Tests context building, caching, and feature extraction functionality.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

from code.agents.context_agent import ContextAgent, ContextCache, ContextCacheEntry
from code.models.context import (
    ContextFeatures,
    GroupContext,
    MessageContext,
    SenderContext,
    UserContext,
)
from code.models.entities import (
    BusinessAccount,
    ConversationType,
    DailyNotificationSummary,
    Group,
    GroupMember,
    MemberRole,
    Message,
    MessageEvent,
    User,
    UserBusinessHistory,
)
from code.models.graph import EntityGraph


class TestContextCache:
    """Tests for ContextCache class."""

    def test_cache_set_and_get(self) -> None:
        """Test basic cache set and get."""
        cache = ContextCache()
        user = User(user_id="u_001", name="Test User")
        context = UserContext(user=user)

        cache.set("u_001", context)
        result = cache.get("u_001")

        assert result is not None
        assert result.user.user_id == "u_001"

    def test_cache_miss(self) -> None:
        """Test cache miss returns None."""
        cache = ContextCache()
        result = cache.get("nonexistent")
        assert result is None

    def test_cache_expiration(self) -> None:
        """Test cache entries expire after TTL."""
        cache = ContextCache(ttl_seconds=0.1)  # 100ms TTL
        user = User(user_id="u_001", name="Test User")
        context = UserContext(user=user)

        cache.set("u_001", context)
        assert cache.get("u_001") is not None

        # Wait for expiration
        import time
        time.sleep(0.15)

        assert cache.get("u_001") is None

    def test_cache_lru_eviction(self) -> None:
        """Test LRU eviction when cache is full."""
        cache = ContextCache(max_size=2)

        user1 = User(user_id="u_001", name="User 1")
        user2 = User(user_id="u_002", name="User 2")
        user3 = User(user_id="u_003", name="User 3")

        cache.set("u_001", UserContext(user=user1))
        cache.set("u_002", UserContext(user=user2))

        assert len(cache) == 2

        # Adding third should evict oldest (u_001)
        cache.set("u_003", UserContext(user=user3))

        assert len(cache) == 2
        assert cache.get("u_001") is None
        assert cache.get("u_002") is not None
        assert cache.get("u_003") is not None

    def test_cache_invalidate(self) -> None:
        """Test cache invalidation."""
        cache = ContextCache()
        user = User(user_id="u_001", name="Test User")
        cache.set("u_001", UserContext(user=user))

        cache.invalidate("u_001")
        assert cache.get("u_001") is None

    def test_cache_clear(self) -> None:
        """Test cache clear."""
        cache = ContextCache()
        user1 = User(user_id="u_001", name="User 1")
        user2 = User(user_id="u_002", name="User 2")

        cache.set("u_001", UserContext(user=user1))
        cache.set("u_002", UserContext(user=user2))

        cache.clear()
        assert len(cache) == 0
        assert cache.get("u_001") is None
        assert cache.get("u_002") is None


class TestContextCacheEntry:
    """Tests for ContextCacheEntry class."""

    def test_entry_not_expired(self) -> None:
        """Test entry is not expired when fresh."""
        user = User(user_id="u_001", name="Test User")
        entry = ContextCacheEntry(
            user_context=UserContext(user=user),
            timestamp=datetime.now(),
            ttl_seconds=300.0,
        )
        assert not entry.is_expired

    def test_entry_expired(self) -> None:
        """Test entry is expired after TTL."""
        user = User(user_id="u_001", name="Test User")
        entry = ContextCacheEntry(
            user_context=UserContext(user=user),
            timestamp=datetime.now() - timedelta(seconds=400),
            ttl_seconds=300.0,
        )
        assert entry.is_expired


class TestContextAgent:
    """Tests for ContextAgent class."""

    @pytest.fixture
    def mock_graph(self) -> EntityGraph:
        """Create a mock EntityGraph with test data."""
        graph = EntityGraph()

        # Add users
        user1 = User(
            user_id="u_001",
            name="Test User",
            messages_opened_30d=100,
            messages_replied_30d=50,
            notifications_dismissed_30d=10,
        )
        user2 = User(user_id="u_002", name="Sender User")
        graph.add_user(user1)
        graph.add_user(user2)

        # Add group
        group = Group(
            group_id="g_001",
            group_name="Test Group",
            group_type="family",
            member_count=5,
            admin_count=1,
            created_at=datetime.now() - timedelta(days=30),
            messages_30d=100,
        )
        graph.add_group(group)

        # Add group memberships
        membership1 = GroupMember(
            group_id="g_001",
            user_id="u_001",
            role=MemberRole.MEMBER,
            joined_at=datetime.now() - timedelta(days=30),
            messages_sent_30d=20,
            group_muted_by_user=False,
        )
        membership2 = GroupMember(
            group_id="g_001",
            user_id="u_002",
            role=MemberRole.ADMIN,
            joined_at=datetime.now() - timedelta(days=30),
            messages_sent_30d=50,
            group_muted_by_user=False,
        )
        graph.add_group_member(membership1)
        graph.add_group_member(membership2)

        # Add business
        business = BusinessAccount(
            business_id="b_001",
            display_name="Test Business",
            brand_name="TestBrand",
            category="e-commerce",
            verified=True,
            official_domain="test.com",
            domain_used_by_sender="test.com",
            account_age_days=500,
            messages_sent_30d=100,
            user_reports_30d=1,
            domain_used_by_sender_age_days=500,
        )
        graph.add_business(business)

        # Add user-business relationship
        ubh = UserBusinessHistory(
            user_id="u_001",
            business_id="b_001",
            why_user_knows_account="purchase",
            last_activity_at=datetime.now() - timedelta(days=5),
            allows_promotions=True,
            activity_count_180d=10,
            messages_opened_30d=5,
            messages_dismissed_30d=1,
            messages_replied_30d=2,
        )
        graph.add_user_business_history(ubh)

        # Add historical messages
        hist_msg = Message(
            message_id="h_001",
            user_id="u_001",
            conversation_type=ConversationType.PERSONAL,
            created_at=datetime.now() - timedelta(days=5),
            sender_user_id="u_002",
            message_text="Hello!",
            forwarded_count=0,
        )
        graph.add_message(hist_msg, is_historical=True)

        # Add message events
        event = MessageEvent(
            user_id="u_001",
            message_id="h_001",
            message_opened=True,
            message_replied=True,
            reaction_time_minutes=5,
            notification_dismissed=False,
            muted_after_message=False,
            message_reported=False,
        )
        graph.add_message_event(event)

        # Add daily notification summary
        summary = DailyNotificationSummary(
            user_id="u_001",
            date=datetime.now().date(),
            notifications_sent=15,
            notifications_dismissed=3,
        )
        graph.add_daily_summary(summary)

        return graph

    @pytest.fixture
    def context_agent(self, mock_graph: EntityGraph) -> ContextAgent:
        """Create ContextAgent with mock graph."""
        return ContextAgent(mock_graph, enable_cache=True)

    def test_init(self, mock_graph: EntityGraph) -> None:
        """Test ContextAgent initialization."""
        agent = ContextAgent(mock_graph, enable_cache=True)
        assert agent._cache is not None

        agent_no_cache = ContextAgent(mock_graph, enable_cache=False)
        assert agent_no_cache._cache is None

    def test_build_user_context(self, context_agent: ContextAgent) -> None:
        """Test building user context."""
        context = context_agent.get_user_context("u_001")

        assert context.user.user_id == "u_001"
        assert len(context.group_memberships) == 1
        assert len(context.business_relationships) == 1

    def test_build_context_personal_message(
        self, context_agent: ContextAgent
    ) -> None:
        """Test building context for personal message."""
        message = Message(
            message_id="msg_001",
            user_id="u_001",
            conversation_type=ConversationType.PERSONAL,
            created_at=datetime.now(),
            sender_user_id="u_002",
            message_text="Hello there!",
            forwarded_count=0,
        )

        context = context_agent.build_context(message)

        assert isinstance(context, MessageContext)
        assert context.message.message_id == "msg_001"
        assert context.user_context.user.user_id == "u_001"
        assert context.sender_context.sender_user_id == "u_002"
        assert context.group_context is None
        assert context.features is not None

    def test_build_context_group_message(
        self, context_agent: ContextAgent
    ) -> None:
        """Test building context for group message."""
        message = Message(
            message_id="msg_002",
            user_id="u_001",
            conversation_type=ConversationType.GROUP,
            group_id="g_001",
            created_at=datetime.now(),
            sender_user_id="u_002",
            message_text="Hello group!",
            forwarded_count=0,
        )

        context = context_agent.build_context(message)

        assert context.group_context is not None
        assert context.group_context.group.group_id == "g_001"
        assert context.group_context.is_sender_admin
        assert not context.group_context.is_user_admin

    def test_build_context_business_message(
        self, context_agent: ContextAgent
    ) -> None:
        """Test building context for business message."""
        message = Message(
            message_id="msg_003",
            user_id="u_001",
            conversation_type=ConversationType.BUSINESS,
            business_id="b_001",
            created_at=datetime.now(),
            message_text="Your order shipped!",
            forwarded_count=0,
        )

        context = context_agent.build_context(message)

        assert context.sender_context.is_business
        assert context.sender_context.business_account is not None
        assert context.sender_context.business_account.verified
        assert context.sender_context.relationship_with_user is not None

    def test_cache_hit(self, context_agent: ContextAgent) -> None:
        """Test that context is cached."""
        # First call - cache miss
        context1 = context_agent.get_user_context("u_001")

        # Second call - cache hit
        context2 = context_agent.get_user_context("u_001")

        assert context1.user.user_id == context2.user.user_id

    def test_cache_invalidation(self, context_agent: ContextAgent) -> None:
        """Test cache invalidation."""
        context_agent.get_user_context("u_001")
        assert len(context_agent._cache) > 0

        context_agent.invalidate_user_cache("u_001")
        assert len(context_agent._cache) == 0

    def test_clear_cache(self, context_agent: ContextAgent) -> None:
        """Test clearing entire cache."""
        context_agent.get_user_context("u_001")
        context_agent.clear_cache()
        assert len(context_agent._cache) == 0


class TestFeatureExtraction:
    """Tests for feature extraction methods."""

    @pytest.fixture
    def mock_graph_with_events(self) -> EntityGraph:
        """Create graph with message events for feature testing."""
        graph = EntityGraph()

        user = User(
            user_id="u_001",
            name="Test User",
            messages_opened_30d=100,
            messages_replied_30d=80,
            notifications_dismissed_30d=5,
        )
        sender = User(user_id="u_002", name="Sender")
        graph.add_user(user)
        graph.add_user(sender)

        # Add multiple historical messages
        for i in range(10):
            msg = Message(
                message_id=f"h_{i:03d}",
                user_id="u_001",
                conversation_type=ConversationType.PERSONAL,
                created_at=datetime.now() - timedelta(days=i),
                sender_user_id="u_002",
                message_text=f"Message {i}",
                forwarded_count=0,
            )
            graph.add_message(msg, is_historical=True)

            # Add events
            event = MessageEvent(
                user_id="u_001",
                message_id=f"h_{i:03d}",
                message_opened=True,
                message_replied=(i % 2 == 0),  # 50% reply rate
                reaction_time_minutes=5,
                notification_dismissed=(i % 5 == 0),  # 20% dismiss rate
                muted_after_message=False,
                message_reported=False,
            )
            graph.add_message_event(event)

        # Add daily summaries
        for i in range(7):
            date = (datetime.now() - timedelta(days=i)).date()
            summary = DailyNotificationSummary(
                user_id="u_001",
                date=date,
                notifications_sent=10 + i,
                notifications_dismissed=2,
            )
            graph.add_daily_summary(summary)

        return graph

    @pytest.fixture
    def feature_agent(self, mock_graph_with_events: EntityGraph) -> ContextAgent:
        """Create agent for feature testing."""
        return ContextAgent(mock_graph_with_events, enable_cache=False)

    def test_features_populated(self, feature_agent: ContextAgent) -> None:
        """Test that features are populated."""
        message = Message(
            message_id="test_msg",
            user_id="u_001",
            conversation_type=ConversationType.PERSONAL,
            created_at=datetime.now(),
            sender_user_id="u_002",
            message_text="Test message",
            forwarded_count=0,
        )

        context = feature_agent.build_context(message)
        features = context.features

        assert features is not None
        assert isinstance(features, ContextFeatures)
        assert 0.0 <= features.relationship_strength <= 1.0
        assert features.interaction_frequency >= 0.0
        assert 0.0 <= features.reply_probability <= 1.0
        assert 0.0 <= features.engagement_score <= 1.0
        assert 0.0 <= features.sender_trust_score <= 1.0

    def test_action_scores_normalized(self, feature_agent: ContextAgent) -> None:
        """Test that action scores are normalized."""
        message = Message(
            message_id="test_msg",
            user_id="u_001",
            conversation_type=ConversationType.PERSONAL,
            created_at=datetime.now(),
            sender_user_id="u_002",
            message_text="Test message",
            forwarded_count=0,
        )

        context = feature_agent.build_context(message)
        features = context.features

        total = features.notify_score + features.digest_score + features.mute_score
        assert abs(total - 1.0) < 0.01  # Should sum to ~1.0

    def test_notification_load_calculation(
        self, feature_agent: ContextAgent
    ) -> None:
        """Test notification load is calculated."""
        message = Message(
            message_id="test_msg",
            user_id="u_001",
            conversation_type=ConversationType.PERSONAL,
            created_at=datetime.now(),
            sender_user_id="u_002",
            message_text="Test message",
            forwarded_count=0,
        )

        context = feature_agent.build_context(message)
        features = context.features

        # Should have some notification load based on daily summaries
        assert features.notification_load >= 0.0
        assert features.notification_load <= 1.0


class TestContextAgentEdgeCases:
    """Tests for edge cases."""

    @pytest.fixture
    def empty_graph(self) -> EntityGraph:
        """Create empty EntityGraph."""
        return EntityGraph()

    def test_unknown_user(self, empty_graph: EntityGraph) -> None:
        """Test handling unknown user."""
        agent = ContextAgent(empty_graph, enable_cache=False)
        context = agent.get_user_context("unknown_user")

        assert context.user.user_id == "unknown_user"
        assert len(context.group_memberships) == 0

    def test_unknown_sender(self, empty_graph: EntityGraph) -> None:
        """Test handling unknown sender."""
        # Add just the receiving user
        user = User(user_id="u_001", name="Test User")
        empty_graph.add_user(user)

        agent = ContextAgent(empty_graph, enable_cache=False)
        message = Message(
            message_id="msg_001",
            user_id="u_001",
            conversation_type=ConversationType.PERSONAL,
            created_at=datetime.now(),
            sender_user_id="unknown_sender",
            message_text="Hello!",
            forwarded_count=0,
        )

        context = agent.build_context(message)

        assert context.sender_context.sender_user_id == "unknown_sender"
        assert context.sender_context.sender_user is None

    def test_no_cache_mode(self, empty_graph: EntityGraph) -> None:
        """Test agent works without cache."""
        user = User(user_id="u_001", name="Test User")
        empty_graph.add_user(user)

        agent = ContextAgent(empty_graph, enable_cache=False)

        # Should work without cache
        context = agent.get_user_context("u_001")
        assert context.user.user_id == "u_001"

        # Clear/invalidate should not error
        agent.clear_cache()
        agent.invalidate_user_cache("u_001")

    def test_message_without_sender(self, empty_graph: EntityGraph) -> None:
        """Test message without sender_user_id (e.g., system message)."""
        user = User(user_id="u_001", name="Test User")
        empty_graph.add_user(user)

        agent = ContextAgent(empty_graph, enable_cache=False)
        message = Message(
            message_id="msg_001",
            user_id="u_001",
            conversation_type=ConversationType.PERSONAL,
            created_at=datetime.now(),
            sender_user_id=None,
            message_text="System notification",
            forwarded_count=0,
        )

        context = agent.build_context(message)

        assert context.sender_context.sender_user_id is None
        assert context.sender_context.sender_user is None
        assert context.features is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
