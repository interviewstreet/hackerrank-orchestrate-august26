"""Quiet-hour, recency, deadline, and notification-fatigue features."""

from __future__ import annotations

from datetime import datetime, time

import pandas as pd


def parse_quiet_window(value: str) -> tuple[time, time]:
    """Parse a HH:MM-HH:MM quiet-hours window."""
    try:
        start_text, end_text = value.split("-", maxsplit=1)
        start = datetime.strptime(start_text, "%H:%M").time()
        end = datetime.strptime(end_text, "%H:%M").time()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid quiet-hours window: {value}") from exc
    return start, end


def is_in_quiet_hours(timestamp: pd.Timestamp, window: str) -> bool:
    """Handle both same-day and overnight quiet-hours windows."""
    start, end = parse_quiet_window(window)
    current = timestamp.time()
    if start <= end:
        return start <= current < end
    return current >= start or current < end
