"""
Pytest Configuration and Fixtures

Provides common fixtures and configuration for all tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Add code directory to path for imports
code_dir = Path(__file__).parent.parent
if str(code_dir) not in sys.path:
    sys.path.insert(0, str(code_dir.parent))

from code.config import Config, get_config
from code.models.graph import EntityGraph
from code.utils.logging import setup_logging


@pytest.fixture(scope="session", autouse=True)
def setup_test_logging() -> None:
    """Initialize logging for test session."""
    setup_logging()


@pytest.fixture(scope="session")
def config() -> Config:
    """Provide the global configuration."""
    return get_config()


@pytest.fixture(scope="session")
def loaded_graph() -> EntityGraph:
    """Provide a pre-loaded entity graph for tests that need real data."""
    from code.agents.data_loader import load_dataset

    return load_dataset()


@pytest.fixture
def sample_user() -> dict:
    """Provide sample user data for testing."""
    return {
        "user_id": "u_test",
        "do_not_disturb_window": "22:00-07:00",
        "messages_opened_30d": 100,
        "messages_replied_30d": 50,
        "notifications_dismissed_30d": 10,
        "messages_reported_30d": 2,
    }


@pytest.fixture
def sample_business() -> dict:
    """Provide sample business data for testing."""
    return {
        "business_id": "b_test",
        "display_name": "Test Business",
        "brand_name": "TestBrand",
        "category": "e-commerce",
        "verified": True,
        "official_domain": "test.com",
        "domain_used_by_sender": "test.com",
        "account_age_days": 500,
        "messages_sent_30d": 100,
        "user_reports_30d": 0,
        "domain_used_by_sender_age_days": 500,
    }


@pytest.fixture
def suspicious_business() -> dict:
    """Provide sample suspicious business data for testing."""
    return {
        "business_id": "b_scam",
        "display_name": "Fake Bank Alerts",
        "brand_name": "FakeBank",
        "category": "banking",
        "verified": False,
        "official_domain": "realbank.com",
        "domain_used_by_sender": "realbank-secure.xyz",
        "account_age_days": 10,
        "messages_sent_30d": 5000,
        "user_reports_30d": 100,
        "domain_used_by_sender_age_days": 3,
    }
