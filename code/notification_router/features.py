from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd

from notification_router.context import DatasetContext
from notification_router.intent import parse_intent
from notification_router.retrieval import Evidence, retrieve_evidence


@dataclass(frozen=True)
class ContextFeatures:
    urgency_adjustment: float
    usefulness_adjustment: float
    risk_adjustment: float
    evidence: Evidence
    forwarded_count: int
    promotions_allowed: Optional[bool]
    context_coverage: float
    in_quiet_hours: bool
    category_affinity: float
    source_affinity: float = 0.0
    source_negative_rate: float = 0.0


def _lookup(
    frame: pd.DataFrame,
    filters: Dict[str, Any],
) -> Dict[str, Any]:
    row = frame
    for column, value in filters.items():
        if column not in row.columns or value is None or pd.isna(value):
            return {}
        row = row[row[column] == value]
    return {} if row.empty else row.iloc[0].to_dict()


def _number(value: Any) -> float:
    return 0.0 if value is None or pd.isna(value) else float(value)


def _same_nonempty(left: Any, right: Any) -> bool:
    return (
        left is not None
        and right is not None
        and not pd.isna(left)
        and not pd.isna(right)
        and str(left) != ""
        and left == right
    )


def _present(value: Any) -> bool:
    return value is not None and not pd.isna(value) and str(value) != ""


def _fatigue_adjustment(
    message: Dict[str, Any],
    context: DatasetContext,
    user: Dict[str, Any],
) -> float:
    adjustment = -0.05 if _number(user.get("notifications_dismissed_30d")) > 15 else 0.0
    summary = context.daily_notification_summary
    incoming_at = pd.to_datetime(message.get("created_at"), errors="coerce")
    if summary.empty or pd.isna(incoming_at):
        return adjustment

    start = incoming_at.normalize() - pd.Timedelta(days=7)
    summary_dates = pd.to_datetime(summary["date"], errors="coerce")
    recent = summary[
        (summary["user_id"] == message.get("user_id"))
        & summary_dates.notna()
        & (summary_dates < incoming_at.normalize())
        & (summary_dates >= start)
    ]
    if recent.empty:
        return adjustment

    sent = recent["notifications_sent"].sum()
    dismissed = recent["notifications_dismissed"].sum()
    if sent >= 20:
        adjustment -= 0.05
    if sent > 0 and dismissed / sent >= 0.6:
        adjustment -= 0.1
    return adjustment


def _in_quiet_hours(message: Dict[str, Any], user: Dict[str, Any]) -> bool:
    window = user.get("do_not_disturb_window")
    created_at = pd.to_datetime(message.get("created_at"), errors="coerce")
    if not _present(window) or pd.isna(created_at):
        return False
    try:
        start_value, end_value = str(window).split("-", 1)
        start = pd.Timestamp(start_value).time()
        end = pd.Timestamp(end_value).time()
    except (TypeError, ValueError):
        return False

    current = created_at.time()
    if start <= end:
        return start <= current < end
    return current >= start or current < end


def _category_affinity(
    message: Dict[str, Any],
    context: DatasetContext,
    intent_type: Optional[str],
) -> float:
    if intent_type is None:
        return 0.0
    incoming_at = pd.to_datetime(message.get("created_at"), errors="coerce")
    if pd.isna(incoming_at):
        return 0.0

    history = context.message_history
    times = pd.to_datetime(history["created_at"], errors="coerce")
    candidates = history[
        (history["user_id"] == message.get("user_id"))
        & times.notna()
        & (times < incoming_at)
    ].tail(30)
    matching_ids = []
    for _, historical in candidates.iterrows():
        historical_type = parse_intent(
            str(historical.get("message_text") or ""),
            str(historical.get("conversation_type") or ""),
        ).primary_type
        if historical_type == intent_type:
            matching_ids.append(historical["message_id"])
    if len(matching_ids) < 2:
        return 0.0

    events = context.message_events[
        (context.message_events["user_id"] == message.get("user_id"))
        & context.message_events["message_id"].isin(matching_ids)
    ]
    if events.empty:
        return 0.0
    scores = (
        events["message_opened"].fillna(0) * 0.05
        + events["message_replied"].fillna(0) * 0.2
        - events["notification_dismissed"].fillna(0) * 0.15
        - events["muted_after_message"].fillna(0) * 0.25
        - events["message_reported"].fillna(0) * 0.35
    )
    return max(-0.05, min(0.1, float(scores.mean())))


def _source_affinity(
    message: Dict[str, Any],
    context: DatasetContext,
) -> tuple[float, float]:
    incoming_at = pd.to_datetime(message.get("created_at"), errors="coerce")
    if pd.isna(incoming_at):
        return 0.0, 0.0
    source_column = {
        "group": "group_id",
        "business": "business_id",
        "personal": "sender_user_id",
    }.get(message.get("conversation_type"))
    source_value = message.get(source_column) if source_column else None
    if not source_column or not _present(source_value):
        return 0.0, 0.0

    history = context.message_history
    times = pd.to_datetime(history["created_at"], errors="coerce")
    candidates = history[
        (history["user_id"] == message.get("user_id"))
        & (history[source_column] == source_value)
        & times.notna()
        & (times < incoming_at)
    ].tail(30)
    if len(candidates) < 2:
        return 0.0, 0.0
    events = context.message_events[
        (context.message_events["user_id"] == message.get("user_id"))
        & context.message_events["message_id"].isin(
            candidates["message_id"]
        )
    ]
    if events.empty:
        return 0.0, 0.0
    positive = (
        events["message_opened"].fillna(0) * 0.04
        + events["message_replied"].fillna(0) * 0.16
    )
    negative_flags = (
        events["notification_dismissed"].fillna(0)
        + events["muted_after_message"].fillna(0)
        + events["message_reported"].fillna(0)
    ).clip(upper=1)
    negative = (
        events["notification_dismissed"].fillna(0) * 0.12
        + events["muted_after_message"].fillna(0) * 0.2
        + events["message_reported"].fillna(0) * 0.3
    )
    affinity = float((positive - negative).mean())
    return (
        max(-0.08, min(0.08, affinity)),
        round(float(negative_flags.mean()), 3),
    )


def extract_context_features(
    message: Dict[str, Any],
    context: DatasetContext,
    intent_type: Optional[str] = None,
) -> ContextFeatures:
    user_id = message.get("user_id")
    group_id = message.get("group_id")
    business_id = message.get("business_id")
    sender_user_id = message.get("sender_user_id")
    conversation_type = message.get("conversation_type")

    evidence = retrieve_evidence(
        message,
        context.message_history,
        context.message_events,
    )
    urgency = 0.0
    usefulness = evidence.usefulness_adjustment
    risk = evidence.risk_adjustment
    if evidence.duplicate_count >= 2:
        usefulness -= 0.05
    if evidence.negative_duplicate_count >= 1:
        usefulness -= 0.1
    if evidence.duplicate_count >= 3:
        risk += 0.05

    user = _lookup(context.users, {"user_id": user_id})
    available_context = int(bool(user)) + int(bool(evidence.message_ids))
    possible_context = 2
    usefulness += _fatigue_adjustment(message, context, user)
    category_affinity = _category_affinity(
        message,
        context,
        intent_type,
    )
    usefulness += category_affinity
    source_affinity, source_negative_rate = _source_affinity(
        message,
        context,
    )
    usefulness += source_affinity
    if source_negative_rate >= 0.6 and intent_type in {
        "promotion",
        "forward",
    }:
        usefulness -= 0.05

    if conversation_type == "group":
        group = _lookup(context.groups, {"group_id": group_id})
        recipient = _lookup(
            context.group_members,
            {"group_id": group_id, "user_id": user_id},
        )
        sender = _lookup(
            context.group_members,
            {"group_id": group_id, "user_id": sender_user_id},
        )
        if not sender and "sender_user_id" not in message:
            sender = recipient
        possible_context += 3
        available_context += sum(bool(value) for value in (group, recipient, sender))

        urgency += 0.15
        if group.get("group_type") in {"society", "family"}:
            usefulness += 0.1
        if sender.get("role") == "admin":
            urgency += 0.05
            usefulness += 0.15
        if recipient.get("role") == "admin":
            usefulness += 0.05
        if _number(recipient.get("group_muted_by_user")) > 0:
            usefulness -= 0.2
        if _number(recipient.get("replies_sent_30d")) >= 3:
            usefulness += 0.05
        if _number(recipient.get("notifications_dismissed_30d")) > 10:
            usefulness -= 0.05

    promotions_allowed: Optional[bool] = None
    if conversation_type == "business":
        business = _lookup(
            context.business_accounts,
            {"business_id": business_id},
        )
        relationship = _lookup(
            context.user_business_history,
            {"user_id": user_id, "business_id": business_id},
        )
        possible_context += 2
        available_context += int(bool(business)) + int(bool(relationship))
        usefulness += 0.1
        if _number(business.get("verified")) == 1:
            usefulness += 0.1
        if _number(business.get("account_age_days")) >= 180:
            usefulness += 0.05
        if _same_nonempty(
            business.get("official_domain"),
            business.get("domain_used_by_sender"),
        ):
            usefulness += 0.05
        elif _present(business.get("official_domain")) and _present(
            business.get("domain_used_by_sender")
        ):
            risk += 0.25
        risk += min(0.4, _number(business.get("user_reports_30d")) * 0.1)

        if relationship:
            allows_promotions = relationship.get("allows_promotions")
            if _present(allows_promotions):
                promotions_allowed = bool(allows_promotions)
            if _number(relationship.get("activity_count_180d")) > 0:
                usefulness += 0.05
            if _number(relationship.get("messages_replied_30d")) > 0:
                usefulness += 0.1
            if _number(relationship.get("messages_opened_30d")) > _number(
                relationship.get("messages_dismissed_30d")
            ):
                usefulness += 0.05

    if conversation_type == "personal":
        urgency += 0.05

    forwarded_count = int(_number(message.get("forwarded_count")))
    if forwarded_count >= 2:
        usefulness -= 0.05
        risk += 0.1
    if forwarded_count >= 5:
        usefulness -= 0.1
        risk += 0.15

    return ContextFeatures(
        urgency_adjustment=urgency,
        usefulness_adjustment=usefulness,
        risk_adjustment=risk,
        evidence=evidence,
        forwarded_count=forwarded_count,
        promotions_allowed=promotions_allowed,
        context_coverage=available_context / possible_context,
        in_quiet_hours=_in_quiet_hours(message, user),
        category_affinity=category_affinity,
        source_affinity=source_affinity,
        source_negative_rate=source_negative_rate,
    )
