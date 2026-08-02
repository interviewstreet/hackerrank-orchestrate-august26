"""Build typed, deterministic context for a single incoming message.

This module answers factual questions such as "is DND active?", "is this group
muted?" and "has this sender appeared before?". It deliberately does not choose
a notification action; routing policy lives in ``baseline.py``.
"""

from __future__ import annotations

from datetime import date, datetime, time

from schemas import (
    BusinessContext,
    DatasetBundle,
    GroupContext,
    MessageContext,
    MessageRecord,
    RecipientContext,
    SenderContext,
)


def parse_bool(value: str | None) -> bool:
    """Parse the dataset's common truthy encodings; missing values are false."""

    return (value or "").strip().lower() in {"1", "true", "yes"}


def parse_int(value: str | None) -> int:
    """Parse optional aggregate fields without allowing malformed rows to crash."""

    try:
        return int((value or "0").strip() or 0)
    except ValueError:
        return 0


def calculate_notification_fatigue(notifications_sent: int, notifications_dismissed: int) -> float:
    """Return a simple bounded proxy for the user's notification fatigue."""

    if notifications_sent <= 0:
        return 0.0
    return max(0.0, min(1.0, notifications_dismissed / notifications_sent))


def is_inside_dnd(created_at: datetime, window: str | None) -> bool:
    """Check a DND window, including windows that cross midnight."""

    if not window or "-" not in window:
        return False
    try:
        start_raw, end_raw = window.split("-", 1)
        start = time.fromisoformat(start_raw)
        end = time.fromisoformat(end_raw)
    except ValueError:
        return False

    current = created_at.time()
    if start <= end:
        return start <= current < end
    return current >= start or current < end


def _summary_precedes_message(summary_date: str | None, message_date: date) -> bool:
    """Prevent daily summaries from leaking future behaviour into a decision."""

    try:
        return date.fromisoformat((summary_date or "").strip()) < message_date
    except ValueError:
        return False


def build_message_context(bundle: DatasetBundle, message: MessageRecord) -> MessageContext:
    """Join raw tables into the typed facts used by classification and policy."""

    user = bundle.users.get(message.user_id, {})
    membership = bundle.group_members.get((message.user_id, message.group_id or ""), {})
    group = bundle.groups.get(message.group_id or "", {})
    business = bundle.businesses.get(message.business_id or "", {})
    relationship = bundle.user_business_history.get((message.user_id, message.business_id or ""), {})

    # Only summaries that existed before the message are eligible. This is a
    # temporal correctness boundary, not merely a ranking preference.
    summaries = [
        row
        for row in bundle.daily_summaries.get(message.user_id, [])
        if _summary_precedes_message(row.get("date"), message.created_at.date())
    ]
    notifications_sent = sum(parse_int(row.get("notifications_sent")) for row in summaries)
    notifications_dismissed = sum(parse_int(row.get("notifications_dismissed")) for row in summaries)

    # Familiarity is also time-scoped: a future conversation must never make a
    # sender appear known at the time of an earlier incoming message.
    previous_sender_messages = 0
    if message.sender_user_id:
        previous_sender_messages = sum(
            record.message.user_id == message.user_id
            and record.message.sender_user_id == message.sender_user_id
            and record.message.created_at < message.created_at
            for record in bundle.historical_records
        )

    recipient_context = RecipientContext(
        inside_dnd=is_inside_dnd(message.created_at, user.get("do_not_disturb_window")),
        do_not_disturb_window=(user.get("do_not_disturb_window") or "").strip() or None,
        notifications_sent=notifications_sent,
        notifications_dismissed=notifications_dismissed,
        notification_fatigue=calculate_notification_fatigue(
            notifications_sent,
            notifications_dismissed,
        ),
        messages_opened_30d=parse_int(user.get("messages_opened_30d")),
        messages_replied_30d=parse_int(user.get("messages_replied_30d")),
        notifications_dismissed_30d=parse_int(user.get("notifications_dismissed_30d")),
        messages_reported_30d=parse_int(user.get("messages_reported_30d")),
    )

    group_context = GroupContext(
        group_id=message.group_id,
        group_type=(group.get("group_type") or "").strip() or None,
        user_role=(membership.get("role") or "").strip() or None,
        member_count=parse_int(group.get("member_count")),
        messages_30d=parse_int(group.get("messages_30d")),
        group_muted=parse_bool(membership.get("group_muted_by_user")),
        messages_read_30d=parse_int(membership.get("messages_read_30d")),
        replies_sent_30d=parse_int(membership.get("replies_sent_30d")),
        notifications_dismissed_30d=parse_int(membership.get("notifications_dismissed_30d")),
    )

    business_context = BusinessContext(
        business_id=message.business_id,
        verified=parse_bool(business.get("verified")),
        domain_match=bool(business)
        and business.get("official_domain") == business.get("domain_used_by_sender"),
        # This is a provisional definition: a described relationship proves
        # familiarity, but not necessarily a currently active transaction.
        active_relationship=bool((relationship.get("why_user_knows_account") or "").strip()),
        relationship_type=(relationship.get("why_user_knows_account") or "").strip() or None,
        allows_promotions=parse_bool(relationship.get("allows_promotions")),
        promotion_opt_out=bool((relationship.get("promotions_opted_out_at") or "").strip()),
        reports_30d=parse_int(business.get("user_reports_30d")),
        activity_count_180d=parse_int(relationship.get("activity_count_180d")),
        messages_opened_30d=parse_int(relationship.get("messages_opened_30d")),
        messages_dismissed_30d=parse_int(relationship.get("messages_dismissed_30d")),
        messages_replied_30d=parse_int(relationship.get("messages_replied_30d")),
    )

    sender_context = SenderContext(
        sender_user_id=message.sender_user_id,
        known_sender=previous_sender_messages > 0,
        previous_message_count=previous_sender_messages,
    )

    return MessageContext(
        recipient=recipient_context,
        group=group_context,
        business=business_context,
        sender=sender_context,
    )
