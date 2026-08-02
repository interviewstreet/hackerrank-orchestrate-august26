"""Signals about the *recipient's* current state: quiet hours, daily
notification load, and their historical engagement baseline (open/reply/
dismiss/report rates), plus their standing within a group they received a
message in.
"""
from __future__ import annotations

import sys
from datetime import datetime, time
from pathlib import Path
from typing import Optional

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


def _to_int(val, default=0) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _parse_time(s: str) -> Optional[time]:
    try:
        h, m = s.strip().split(":")
        return time(int(h), int(m))
    except (ValueError, AttributeError):
        return None


def is_quiet_hours(do_not_disturb_window: str, created_at: str) -> bool:
    """`do_not_disturb_window` like "22:00-07:00". Handles windows that wrap
    past midnight. Returns False if either input is missing/unparseable.
    """
    if not do_not_disturb_window or "-" not in do_not_disturb_window:
        return False
    try:
        start_s, end_s = do_not_disturb_window.split("-")
    except ValueError:
        return False
    start, end = _parse_time(start_s), _parse_time(end_s)
    if start is None or end is None:
        return False
    try:
        msg_dt = datetime.fromisoformat(created_at.strip())
    except (ValueError, AttributeError):
        return False
    t = msg_dt.time()
    if start <= end:
        return start <= t <= end
    # window wraps past midnight, e.g. 22:00-07:00
    return t >= start or t <= end


def user_engagement_baseline(user_row: dict) -> dict:
    """Coarse per-user engagement ratios from their 30-day rollup counts."""
    if not user_row:
        return {
            "opens_30d": 0,
            "replies_30d": 0,
            "dismissed_30d": 0,
            "reported_30d": 0,
            "dismiss_rate": 0.0,
            "report_rate": 0.0,
        }
    opens = _to_int(user_row.get("messages_opened_30d"))
    replies = _to_int(user_row.get("messages_replied_30d"))
    dismissed = _to_int(user_row.get("notifications_dismissed_30d"))
    reported = _to_int(user_row.get("messages_reported_30d"))
    total = opens + dismissed
    return {
        "opens_30d": opens,
        "replies_30d": replies,
        "dismissed_30d": dismissed,
        "reported_30d": reported,
        "dismiss_rate": (dismissed / total) if total else 0.0,
        "report_rate": (reported / opens) if opens else 0.0,
    }


def daily_load_state(daily_row: dict) -> dict:
    if not daily_row:
        return {"notifications_sent": 0, "notifications_dismissed": 0, "is_saturated": False}
    sent = _to_int(daily_row.get("notifications_sent"))
    dismissed = _to_int(daily_row.get("notifications_dismissed"))
    return {
        "notifications_sent": sent,
        "notifications_dismissed": dismissed,
        "is_saturated": sent >= config.HIGH_DAILY_LOAD_THRESHOLD,
    }


def group_recipient_state(group_member_row: dict) -> dict:
    """The receiving user's own relationship to a group they got a message
    in: muted state and how often they engage with it.
    """
    if not group_member_row:
        return {"is_group_muted": False, "role": "member", "dismiss_rate": 0.0}
    read = _to_int(group_member_row.get("messages_read_30d"))
    dismissed = _to_int(group_member_row.get("notifications_dismissed_30d"))
    total = read + dismissed
    role = (group_member_row.get("role") or "member").strip().lower()
    return {
        "is_group_muted": group_member_row.get("group_muted_by_user") in ("1", 1, True, "true", "True"),
        "role": role,
        "is_admin": role == "admin",
        "dismiss_rate": (dismissed / total) if total else 0.0,
    }
