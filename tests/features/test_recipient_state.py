import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent.parent / "code"
sys.path.insert(0, str(CODE_DIR))

from features import recipient_state as rs  # noqa: E402


def test_is_quiet_hours_expected():
    # 22:00-07:00 window, message sent at 23:30 -> inside quiet hours
    assert rs.is_quiet_hours("22:00-07:00", "2026-07-31 23:30") is True
    assert rs.is_quiet_hours("22:00-07:00", "2026-07-31 12:00") is False


def test_is_quiet_hours_wraps_midnight_edge():
    # window wraps past midnight; 03:00 should still be inside it
    assert rs.is_quiet_hours("22:00-07:00", "2026-07-31 03:00") is True


def test_is_quiet_hours_malformed_input_failure():
    assert rs.is_quiet_hours("", "2026-07-31 23:30") is False
    assert rs.is_quiet_hours("22:00-07:00", "not-a-date") is False
    assert rs.is_quiet_hours("garbage", "2026-07-31 23:30") is False
