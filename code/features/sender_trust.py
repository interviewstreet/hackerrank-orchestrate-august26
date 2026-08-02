"""Signals about how trustworthy the *sender* of a message is: business
verification/domain match, account age, report rate, and group admin/role
standing for group senders.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


def _to_int(val, default=0) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def business_trust(business_row: dict) -> dict:
    """Trust signals for a business sender. Empty dict in -> neutral/unknown."""
    if not business_row:
        return {
            "has_business": False,
            "verified": False,
            "domain_mismatch": False,
            "account_age_days": None,
            "is_new_domain": False,
            "user_reports_30d": 0,
            "high_reports": False,
        }

    official = (business_row.get("official_domain") or "").strip().lower()
    used = (business_row.get("domain_used_by_sender") or "").strip().lower()
    domain_mismatch = bool(official) and bool(used) and official != used

    account_age = _to_int(business_row.get("account_age_days"), default=None) if business_row.get(
        "account_age_days"
    ) not in (None, "") else None
    domain_age = _to_int(business_row.get("domain_used_by_sender_age_days"), default=None) if business_row.get(
        "domain_used_by_sender_age_days"
    ) not in (None, "") else None
    is_new_domain = domain_age is not None and domain_age < config.NEW_SENDER_DOMAIN_AGE_DAYS

    reports = _to_int(business_row.get("user_reports_30d"), default=0)

    return {
        "has_business": True,
        "verified": business_row.get("verified") in ("1", 1, True, "true", "True"),
        "domain_mismatch": domain_mismatch,
        "account_age_days": account_age,
        "is_new_domain": is_new_domain,
        "user_reports_30d": reports,
        "high_reports": reports >= config.HIGH_REPORT_COUNT,
        "brand_name": business_row.get("brand_name") or business_row.get("display_name") or "",
        "category": business_row.get("category", ""),
    }


def group_sender_trust(group_member_row: dict) -> dict:
    """Trust signals for the *sender's* standing within a group (admin/role,
    activity level). `group_member_row` should be the group_members.csv row
    for (group_id, sender_user_id).
    """
    if not group_member_row:
        return {"role": "unknown", "is_admin": False}
    role = (group_member_row.get("role") or "member").strip().lower()
    return {
        "role": role,
        "is_admin": role == "admin",
        "messages_sent_30d": _to_int(group_member_row.get("messages_sent_30d")),
    }
