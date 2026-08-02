"""
Unit Tests for Dataset Loader

Tests loading, validation, and graph building functionality.
"""

from __future__ import annotations

import csv
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from code.agents.data_loader import DataLoadError, DatasetLoader, load_dataset
from code.config import Config, PathConfig
from code.models.entities import ConversationType, MemberRole


class TestDatasetLoader:
    """Tests for DatasetLoader class."""

    @pytest.fixture
    def temp_dataset_dir(self, tmp_path: Path) -> Path:
        """Create a temporary dataset directory with test CSV files."""
        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir()

        # Create users.csv
        users_csv = dataset_dir / "users.csv"
        with open(users_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "user_id",
                    "do_not_disturb_window",
                    "messages_opened_30d",
                    "messages_replied_30d",
                    "notifications_dismissed_30d",
                    "messages_reported_30d",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "user_id": "u_001",
                    "do_not_disturb_window": "22:00-07:00",
                    "messages_opened_30d": "100",
                    "messages_replied_30d": "50",
                    "notifications_dismissed_30d": "10",
                    "messages_reported_30d": "2",
                }
            )
            writer.writerow(
                {
                    "user_id": "u_002",
                    "do_not_disturb_window": "",
                    "messages_opened_30d": "200",
                    "messages_replied_30d": "75",
                    "notifications_dismissed_30d": "5",
                    "messages_reported_30d": "0",
                }
            )

        # Create groups.csv
        groups_csv = dataset_dir / "groups.csv"
        with open(groups_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "group_id",
                    "group_name",
                    "group_type",
                    "member_count",
                    "admin_count",
                    "created_at",
                    "messages_30d",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "group_id": "g_001",
                    "group_name": "Family Chat",
                    "group_type": "family",
                    "member_count": "10",
                    "admin_count": "2",
                    "created_at": "2025-01-01 00:00:00",
                    "messages_30d": "500",
                }
            )

        # Create group_members.csv
        group_members_csv = dataset_dir / "group_members.csv"
        with open(group_members_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "group_id",
                    "user_id",
                    "role",
                    "joined_at",
                    "messages_sent_30d",
                    "messages_read_30d",
                    "replies_sent_30d",
                    "notifications_dismissed_30d",
                    "group_muted_by_user",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "group_id": "g_001",
                    "user_id": "u_001",
                    "role": "admin",
                    "joined_at": "2025-01-01 00:00:00",
                    "messages_sent_30d": "50",
                    "messages_read_30d": "400",
                    "replies_sent_30d": "20",
                    "notifications_dismissed_30d": "5",
                    "group_muted_by_user": "0",
                }
            )
            writer.writerow(
                {
                    "group_id": "g_001",
                    "user_id": "u_002",
                    "role": "member",
                    "joined_at": "2025-01-15 00:00:00",
                    "messages_sent_30d": "10",
                    "messages_read_30d": "300",
                    "replies_sent_30d": "5",
                    "notifications_dismissed_30d": "2",
                    "group_muted_by_user": "1",
                }
            )

        # Create business_accounts.csv
        business_csv = dataset_dir / "business_accounts.csv"
        with open(business_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "business_id",
                    "display_name",
                    "brand_name",
                    "category",
                    "verified",
                    "official_domain",
                    "domain_used_by_sender",
                    "account_age_days",
                    "messages_sent_30d",
                    "user_reports_30d",
                    "domain_used_by_sender_age_days",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "business_id": "b_001",
                    "display_name": "Amazon India",
                    "brand_name": "Amazon",
                    "category": "e-commerce",
                    "verified": "1",
                    "official_domain": "amazon.in",
                    "domain_used_by_sender": "amazon.in",
                    "account_age_days": "1000",
                    "messages_sent_30d": "5000",
                    "user_reports_30d": "10",
                    "domain_used_by_sender_age_days": "1000",
                }
            )
            # Suspicious business with domain mismatch
            writer.writerow(
                {
                    "business_id": "b_002",
                    "display_name": "Fake Bank",
                    "brand_name": "FakeBank",
                    "category": "banking",
                    "verified": "0",
                    "official_domain": "realbank.com",
                    "domain_used_by_sender": "fake-realbank.com",
                    "account_age_days": "10",
                    "messages_sent_30d": "1000",
                    "user_reports_30d": "50",
                    "domain_used_by_sender_age_days": "5",
                }
            )

        # Create user_business_history.csv
        ubh_csv = dataset_dir / "user_business_history.csv"
        with open(ubh_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "user_id",
                    "business_id",
                    "why_user_knows_account",
                    "last_activity_at",
                    "allows_promotions",
                    "promotions_opted_out_at",
                    "activity_count_180d",
                    "messages_opened_30d",
                    "messages_dismissed_30d",
                    "messages_replied_30d",
                    "last_reply_at",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "user_id": "u_001",
                    "business_id": "b_001",
                    "why_user_knows_account": "purchase",
                    "last_activity_at": "2026-07-15 10:00:00",
                    "allows_promotions": "1",
                    "promotions_opted_out_at": "",
                    "activity_count_180d": "5",
                    "messages_opened_30d": "3",
                    "messages_dismissed_30d": "1",
                    "messages_replied_30d": "2",
                    "last_reply_at": "2026-07-10 08:00:00",
                }
            )

        # Create messages.csv
        messages_csv = dataset_dir / "messages.csv"
        with open(messages_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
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
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "message_id": "msg_001",
                    "user_id": "u_001",
                    "conversation_type": "business",
                    "group_id": "",
                    "business_id": "b_001",
                    "sender_user_id": "",
                    "created_at": "2026-07-18 10:00:00",
                    "message_text": "Your order has been shipped!",
                    "media_type": "",
                    "media_id": "",
                    "forwarded_count": "0",
                }
            )
            writer.writerow(
                {
                    "message_id": "msg_002",
                    "user_id": "u_001",
                    "conversation_type": "group",
                    "group_id": "g_001",
                    "business_id": "",
                    "sender_user_id": "u_002",
                    "created_at": "2026-07-18 11:00:00",
                    "message_text": "Good morning everyone!",
                    "media_type": "",
                    "media_id": "",
                    "forwarded_count": "7",
                }
            )

        # Create message_history.csv
        history_csv = dataset_dir / "message_history.csv"
        with open(history_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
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
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "message_id": "message_0001",
                    "user_id": "u_001",
                    "conversation_type": "personal",
                    "group_id": "",
                    "business_id": "",
                    "sender_user_id": "u_002",
                    "created_at": "2026-07-01 10:00:00",
                    "message_text": "Hey, how are you?",
                    "media_type": "",
                    "media_id": "",
                    "forwarded_count": "0",
                }
            )

        # Create message_events.csv
        events_csv = dataset_dir / "message_events.csv"
        with open(events_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "user_id",
                    "message_id",
                    "message_opened",
                    "message_replied",
                    "reaction_time_minutes",
                    "notification_dismissed",
                    "muted_after_message",
                    "message_reported",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "user_id": "u_001",
                    "message_id": "message_0001",
                    "message_opened": "1",
                    "message_replied": "1",
                    "reaction_time_minutes": "2",
                    "notification_dismissed": "0",
                    "muted_after_message": "0",
                    "message_reported": "0",
                }
            )

        # Create daily_notification_summary.csv
        summary_csv = dataset_dir / "daily_notification_summary.csv"
        with open(summary_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "user_id",
                    "date",
                    "notifications_sent",
                    "notifications_dismissed",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "user_id": "u_001",
                    "date": "2026-07-17",
                    "notifications_sent": "10",
                    "notifications_dismissed": "2",
                }
            )

        # Create images.csv
        images_csv = dataset_dir / "images.csv"
        with open(images_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image_id", "file_path"])
            writer.writeheader()
            writer.writerow({"image_id": "img_001", "file_path": "media/images/img_001.jpg"})

        # Create voice_notes.csv
        voice_csv = dataset_dir / "voice_notes.csv"
        with open(voice_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["voice_note_id", "file_path"])
            writer.writeheader()
            writer.writerow({"voice_note_id": "vn_001", "file_path": "media/audio/vn_001.mp3"})

        # Create sample_messages.csv
        sample_csv = dataset_dir / "sample_messages.csv"
        with open(sample_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "message_id",
                    "action",
                    "message_type",
                    "reason",
                    "confidence",
                    "evidence_message_ids",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "message_id": "msg_001",
                    "action": "notify",
                    "message_type": "business_update",
                    "reason": "Shipping update from trusted business",
                    "confidence": "0.85",
                    "evidence_message_ids": "message_0001",
                }
            )

        # Create output.csv (empty template)
        output_csv = dataset_dir / "output.csv"
        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "message_id",
                    "action",
                    "message_type",
                    "reason",
                    "confidence",
                    "evidence_message_ids",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "message_id": "msg_001",
                    "action": "",
                    "message_type": "",
                    "reason": "",
                    "confidence": "",
                    "evidence_message_ids": "",
                }
            )

        return dataset_dir

    @pytest.fixture
    def test_config(self, temp_dataset_dir: Path) -> Config:
        """Create a test configuration using the temp dataset."""
        paths = PathConfig(
            project_root=temp_dataset_dir.parent,
            dataset_dir=temp_dataset_dir,
            output_dir=temp_dataset_dir.parent / "output",
            code_dir=temp_dataset_dir.parent / "code",
        )
        return Config(paths=paths)

    def test_load_users(self, test_config: Config) -> None:
        """Test loading users from CSV."""
        loader = DatasetLoader(test_config)
        users = loader.load_users()

        assert len(users) == 2
        assert users[0].user_id == "u_001"
        assert users[0].do_not_disturb_window == "22:00-07:00"
        assert users[0].messages_opened_30d == 100
        assert users[0].messages_replied_30d == 50
        assert users[1].user_id == "u_002"
        assert users[1].do_not_disturb_window is None

    def test_load_groups(self, test_config: Config) -> None:
        """Test loading groups from CSV."""
        loader = DatasetLoader(test_config)
        groups = loader.load_groups()

        assert len(groups) == 1
        assert groups[0].group_id == "g_001"
        assert groups[0].group_name == "Family Chat"
        assert groups[0].group_type == "family"
        assert groups[0].member_count == 10
        assert groups[0].is_active  # messages_30d > 10

    def test_load_group_members(self, test_config: Config) -> None:
        """Test loading group memberships."""
        loader = DatasetLoader(test_config)
        members = loader.load_group_members()

        assert len(members) == 2
        admin = next(m for m in members if m.role == MemberRole.ADMIN)
        assert admin.user_id == "u_001"
        assert not admin.group_muted_by_user

        member = next(m for m in members if m.role == MemberRole.MEMBER)
        assert member.user_id == "u_002"
        assert member.group_muted_by_user

    def test_load_business_accounts(self, test_config: Config) -> None:
        """Test loading business accounts."""
        loader = DatasetLoader(test_config)
        businesses = loader.load_business_accounts()

        assert len(businesses) == 2

        # Verified business
        amazon = next(b for b in businesses if b.business_id == "b_001")
        assert amazon.verified
        assert not amazon.has_domain_mismatch
        assert not amazon.is_suspicious

        # Suspicious business
        fake = next(b for b in businesses if b.business_id == "b_002")
        assert not fake.verified
        assert fake.has_domain_mismatch
        assert fake.is_suspicious
        assert fake.trust_score < 0.5

    def test_load_messages(self, test_config: Config) -> None:
        """Test loading messages to route."""
        loader = DatasetLoader(test_config)
        messages = loader.load_messages()

        assert len(messages) == 2

        business_msg = next(m for m in messages if m.message_id == "msg_001")
        assert business_msg.conversation_type == ConversationType.BUSINESS
        assert business_msg.business_id == "b_001"
        assert not business_msg.is_forwarded

        group_msg = next(m for m in messages if m.message_id == "msg_002")
        assert group_msg.conversation_type == ConversationType.GROUP
        assert group_msg.group_id == "g_001"
        assert group_msg.is_heavily_forwarded  # forwarded_count >= 5

    def test_load_all_and_build_graph(self, test_config: Config) -> None:
        """Test loading all data and building the graph."""
        loader = DatasetLoader(test_config)
        graph = loader.load_all()

        # Check graph statistics
        stats = graph.get_stats()
        assert stats["users"] == 2
        assert stats["groups"] == 1
        assert stats["businesses"] == 2
        assert stats["messages"] == 2
        assert stats["historical_messages"] == 1
        assert stats["images"] == 1
        assert stats["voice_notes"] == 1

    def test_graph_lookups(self, test_config: Config) -> None:
        """Test graph lookup functionality."""
        loader = DatasetLoader(test_config)
        graph = loader.load_all()

        # User lookup
        user = graph.get_user("u_001")
        assert user is not None
        assert user.messages_opened_30d == 100

        # Group lookup
        group = graph.get_group("g_001")
        assert group is not None
        assert group.group_name == "Family Chat"

        # Business lookup
        business = graph.get_business("b_001")
        assert business is not None
        assert business.verified

        # Message lookup
        msg = graph.get_message("msg_001")
        assert msg is not None
        assert msg.message_text == "Your order has been shipped!"

        # Historical message lookup
        hist_msg = graph.get_message("message_0001")
        assert hist_msg is not None

        # Group members lookup
        members = graph.get_group_members("g_001")
        assert len(members) == 2

        # User groups lookup
        user_groups = graph.get_user_groups("u_001")
        assert len(user_groups) == 1
        assert user_groups[0].is_admin

        # User-business relationship lookup
        rel = graph.get_user_business_relationship("u_001", "b_001")
        assert rel is not None
        assert rel.why_user_knows_account == "purchase"

        # Message event lookup
        event = graph.get_message_event("message_0001")
        assert event is not None
        assert event.message_opened
        assert event.message_replied

    def test_suspicious_business_detection(self, test_config: Config) -> None:
        """Test that suspicious businesses are detected."""
        loader = DatasetLoader(test_config)
        graph = loader.load_all()

        suspicious = graph.get_suspicious_businesses()
        assert len(suspicious) == 1
        assert suspicious[0].business_id == "b_002"

    def test_graph_validation(self, test_config: Config) -> None:
        """Test graph validation."""
        loader = DatasetLoader(test_config)
        loader.load_all()
        issues = loader.validate_graph()

        # Should pass with no issues for valid test data
        assert len(issues) == 0

    def test_load_missing_file(self, test_config: Config) -> None:
        """Test handling of missing files."""
        # Delete a file
        test_config.paths.users_csv.unlink()

        loader = DatasetLoader(test_config)
        with pytest.raises(DataLoadError) as exc_info:
            loader.load_users()

        assert "File not found" in str(exc_info.value)

    def test_user_engagement_score(self, test_config: Config) -> None:
        """Test user engagement score calculation."""
        loader = DatasetLoader(test_config)
        users = loader.load_users()

        user = users[0]  # u_001
        # opened=100, replied=50, dismissed=10
        # positive = 150, total = 160
        expected = 150 / 160
        assert abs(user.engagement_score - expected) < 0.01


class TestLoadDatasetFunction:
    """Tests for the convenience load_dataset function."""

    def test_load_dataset_with_real_data(self) -> None:
        """Test loading the actual dataset."""
        # This test uses the real dataset
        graph = load_dataset()

        stats = graph.get_stats()
        assert stats["users"] > 0
        assert stats["messages"] > 0
        assert stats["groups"] > 0
        assert stats["businesses"] > 0

    def test_load_dataset_message_count(self) -> None:
        """Verify we load exactly 110 messages to route."""
        graph = load_dataset()
        assert len(graph.messages) == 110

    def test_load_dataset_historical_messages(self) -> None:
        """Verify historical messages are loaded."""
        graph = load_dataset()
        assert len(graph.historical_messages) > 0

    def test_all_messages_have_users(self) -> None:
        """Verify all messages reference valid users."""
        graph = load_dataset()

        for msg in graph.messages.all():
            user = graph.get_user(msg.user_id)
            assert user is not None, f"Message {msg.message_id} has invalid user {msg.user_id}"


class TestEntityProperties:
    """Tests for entity property calculations."""

    def test_business_trust_score_verified(self) -> None:
        """Test trust score for verified businesses."""
        business = BusinessAccount(
            business_id="b_test",
            display_name="Test",
            brand_name="Test",
            category="e-commerce",
            verified=True,
            official_domain="test.com",
            domain_used_by_sender="test.com",
            account_age_days=500,
            messages_sent_30d=100,
            user_reports_30d=0,
            domain_used_by_sender_age_days=500,
        )
        assert business.trust_score > 0.7
        assert not business.is_suspicious

    def test_business_trust_score_suspicious(self) -> None:
        """Test trust score for suspicious businesses."""
        business = BusinessAccount(
            business_id="b_test",
            display_name="Test",
            brand_name="Test",
            category="banking",
            verified=False,
            official_domain="realbank.com",
            domain_used_by_sender="fake-realbank.com",
            account_age_days=10,
            messages_sent_30d=1000,
            user_reports_30d=50,
            domain_used_by_sender_age_days=5,
        )
        assert business.trust_score < 0.3
        assert business.is_suspicious
        assert business.has_domain_mismatch

    def test_message_properties(self) -> None:
        """Test message computed properties."""
        # Text-only message
        text_msg = Message(
            message_id="m1",
            user_id="u1",
            conversation_type=ConversationType.PERSONAL,
            created_at=datetime.now(),
            message_text="Hello",
            forwarded_count=0,
        )
        assert not text_msg.has_media
        assert not text_msg.is_forwarded

        # Image message
        img_msg = Message(
            message_id="m2",
            user_id="u1",
            conversation_type=ConversationType.PERSONAL,
            created_at=datetime.now(),
            media_type="image",
            media_id="img_001",
            forwarded_count=10,
        )
        assert img_msg.has_media
        assert img_msg.is_image
        assert img_msg.is_heavily_forwarded

    def test_group_member_properties(self) -> None:
        """Test group member computed properties."""
        admin = GroupMember(
            group_id="g1",
            user_id="u1",
            role=MemberRole.ADMIN,
            joined_at=datetime.now(),
            messages_sent_30d=50,
            group_muted_by_user=False,
        )
        assert admin.is_admin
        assert admin.is_active_member

        muted_member = GroupMember(
            group_id="g1",
            user_id="u2",
            role=MemberRole.MEMBER,
            joined_at=datetime.now(),
            messages_sent_30d=0,
            group_muted_by_user=True,
        )
        assert not muted_member.is_admin
        assert not muted_member.is_active_member


# Import BusinessAccount for the entity property tests
from code.models.entities import BusinessAccount, GroupMember, Message


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
