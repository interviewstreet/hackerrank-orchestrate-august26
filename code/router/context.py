"""Deterministic, provider-neutral message context assembly.

This module joins one already-validated incoming message
(`dataset/messages.csv`) to the user/group/business/relationship/history/
event/notification-load signals a later policy/evaluation phase will need,
without deciding an action or message type.

It consumes `router.ingestion.IngestedDataset` (the already-ingested,
null-normalized participant-facing tables) and returns a dedicated,
immutable, typed `AssembledContext` result. `router.models.MessageContext`
is used unchanged as the base incoming-message contract inside that result;
this module never constructs it with anything other than the two fields it
already defines, and never mutates it.

No routing/classification/policy scoring, output-record creation,
submission output, or provider/media/broker/network behavior lives here.
Only the incoming message's own `message_text` is read and passed through
to the base `MessageContext`; no other message content (this message's or
any historical message's) is parsed or interpreted here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Mapping

from router.ingestion import IngestedDataset
from router.models import MessageContext

_NO_EVIDENCE = "none"

# Small, documented maximum number of historical evidence ids surfaced per
# assembled context. Keeps the result deterministic and bounded regardless
# of how much history a user/group/business pair accumulates.
_MAX_EVIDENCE = 3

# Timestamp format shared by every `created_at`/`last_activity_at` cell in
# the dataset contract (see AGENTS.md / dataset/*.csv): `YYYY-MM-DD HH:MM`.
_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M"

# Named, documented recency threshold for `RelationshipSignal.is_recent`:
# a user-business relationship's `last_activity_at` counts as "recent" only
# when it falls within this many days of the incoming message's own
# `created_at`. 180 days is used because it matches the granularity of the
# already-provided `activity_count_180d` source field in
# `user_business_history.csv`, so this derived signal stays consistent with
# that existing 180-day window rather than introducing a second, different
# duration.
_RECENCY_THRESHOLD_DAYS = 180


class ContextError(Exception):
    """Raised when `assemble_context` cannot assemble context for the given
    identifier: the identifier does not reference a known incoming message
    row (including historical `message_####` ids, which are never incoming
    messages)."""


@dataclass(frozen=True)
class GroupSignal:
    """Group membership and mute-state signal for the message's user in the
    message's group. Only present for group-conversation messages whose
    group_id is known."""

    group_id: str
    is_member: bool
    muted_by_user: bool


@dataclass(frozen=True)
class BusinessSignal:
    """Business verification and official-vs-sender-domain mismatch signal.
    Only present for business-conversation messages whose business_id is
    known."""

    business_id: str
    verified: bool
    domain_mismatch: bool


@dataclass(frozen=True)
class RelationshipSignal:
    """User-business promotion consent and relationship recency/activity
    signal, sourced from `user_business_history.csv`. Only present when a
    matching (user_id, business_id) row exists.

    `allows_promotions` and `is_recent` are deliberately independent of one
    another:

    - `allows_promotions` reflects only the source `allows_promotions`
      consent field; it is never affected by recency.
    - `is_recent` reflects only whether `last_activity_at` falls within
      `_RECENCY_THRESHOLD_DAYS` days of the incoming message's own
      `created_at` (never wall-clock time, and never affected by
      `promotions_opted_out_at`). A missing or unparseable
      `last_activity_at`, or one that is in the future relative to the
      incoming message, deterministically yields `is_recent=False`.
    """

    business_id: str
    allows_promotions: bool
    is_recent: bool
    last_activity_at: str | None
    activity_count_180d: int | None


@dataclass(frozen=True)
class NotificationLoad:
    """Deterministic notification-load signal from
    `daily_notification_summary.csv`, aggregated over the user's latest
    available date only (ties on the same latest date are summed). Never
    uses wall-clock time; "latest" means the maximum `date` value present
    for this user in the ingested dataset."""

    latest_date: str | None
    notifications_sent: int | None
    notifications_dismissed: int | None


@dataclass(frozen=True)
class EvidenceSignal:
    """Event-derived summary for one piece of selected historical evidence.
    Carries only IDs and boolean/derived event outcomes -- never the
    historical message's own text, media reference, or any other raw
    corpus content."""

    message_id: str
    opened: bool | None
    replied: bool | None
    reported: bool | None


@dataclass(frozen=True)
class AssembledContext:
    """Immutable, typed, deterministic context for one incoming message,
    assembled ahead of (and independent from) any routing/policy decision.

    Wraps the existing, unmodified `router.models.MessageContext` as `base`
    rather than replacing or altering it, and adds the additional typed
    signals a later policy/evaluation phase needs. All identifiers here are
    the dataset's own source IDs (never invented/opaque handles), and
    `evidence_message_ids` follows the same `'none'`-or-semicolon-joined
    convention already used elsewhere in this codebase.
    """

    base: MessageContext

    message_id: str
    user_id: str
    conversation_type: str | None
    group_id: str | None
    business_id: str | None
    sender_user_id: str | None

    group: GroupSignal | None
    business: BusinessSignal | None
    relationship: RelationshipSignal | None

    user_dnd_window: str | None
    notification_load: NotificationLoad

    evidence: tuple[EvidenceSignal, ...]
    evidence_message_ids: str


def _truthy(value: str | None) -> bool:
    """Interpret a normalized CSV cell as a boolean flag. Ingestion already
    normalizes null-like spellings to `None`; treat that (and an explicit
    `'0'`) as false, anything else present as true."""
    if value is None:
        return False
    return value.strip() not in {"", "0"}


def _find_message_row(dataset: IngestedDataset, message_id: str) -> Mapping[str, str | None]:
    for row in dataset["messages"].rows:
        if row.get("message_id") == message_id:
            return row
    raise ContextError(
        f"assemble_context requires a known incoming message_id from "
        f"messages.csv, got {message_id!r}"
    )


def _build_group_signal(
    dataset: IngestedDataset, user_id: str, group_id: str | None
) -> GroupSignal | None:
    if group_id is None:
        return None
    for row in dataset["group_members"].rows:
        if row.get("group_id") == group_id and row.get("user_id") == user_id:
            return GroupSignal(
                group_id=group_id,
                is_member=True,
                muted_by_user=_truthy(row.get("group_muted_by_user")),
            )
    return GroupSignal(group_id=group_id, is_member=False, muted_by_user=False)


def _build_business_signal(
    dataset: IngestedDataset, business_id: str | None
) -> BusinessSignal | None:
    if business_id is None:
        return None
    for row in dataset["business_accounts"].rows:
        if row.get("business_id") == business_id:
            official_domain = row.get("official_domain")
            sender_domain = row.get("domain_used_by_sender")
            return BusinessSignal(
                business_id=business_id,
                verified=_truthy(row.get("verified")),
                domain_mismatch=(
                    official_domain is not None
                    and sender_domain is not None
                    and official_domain != sender_domain
                ),
            )
    # Business referenced but not found in the catalog: no verification
    # basis exists, so report the most conservative signal rather than
    # fabricating trust. Cross-file referential integrity for business_id
    # is already validated as fatal by router.validation.
    return BusinessSignal(business_id=business_id, verified=False, domain_mismatch=True)


def _parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _parse_timestamp(value: str | None) -> datetime | None:
    """Parse a dataset timestamp cell (`YYYY-MM-DD HH:MM`) into a naive
    `datetime`. Returns `None` for a missing value or any value that fails
    to parse, so callers can fail safe deterministically rather than
    raising."""
    if value is None:
        return None
    try:
        return datetime.strptime(value, _TIMESTAMP_FORMAT)
    except ValueError:
        return None


def _is_recent_activity(last_activity_at: str | None, anchor_created_at: str | None) -> bool:
    """Determine relationship recency purely from elapsed time, anchored to
    the incoming message's own `created_at` -- never wall-clock time, and
    never influenced by promotion consent/opt-out.

    Deterministic, safe-by-default rules:
    - a missing or unparseable `last_activity_at` is never recent;
    - a missing or unparseable anchor `created_at` is never recent (there
      is no valid basis for a time comparison);
    - a `last_activity_at` in the future relative to the anchor is never
      recent (it is not a valid record of *past* activity relative to this
      message);
    - otherwise, recent means within `_RECENCY_THRESHOLD_DAYS` days
      (inclusive) of the anchor, judged on the full elapsed duration
      (not truncated to whole days): e.g. exactly 180 days 0 hours is
      recent, but 180 days plus any nonzero remainder (e.g. 180 days 23
      hours) is not.
    """
    last_activity = _parse_timestamp(last_activity_at)
    anchor = _parse_timestamp(anchor_created_at)
    if last_activity is None or anchor is None:
        return False
    if last_activity > anchor:
        return False
    return (anchor - last_activity) <= timedelta(days=_RECENCY_THRESHOLD_DAYS)


def _build_relationship_signal(
    dataset: IngestedDataset,
    user_id: str,
    business_id: str | None,
    anchor_created_at: str | None,
) -> RelationshipSignal | None:
    if business_id is None:
        return None
    for row in dataset["user_business_history"].rows:
        if row.get("user_id") == user_id and row.get("business_id") == business_id:
            last_activity_at = row.get("last_activity_at")
            return RelationshipSignal(
                business_id=business_id,
                allows_promotions=_truthy(row.get("allows_promotions")),
                is_recent=_is_recent_activity(last_activity_at, anchor_created_at),
                last_activity_at=last_activity_at,
                activity_count_180d=_parse_int(row.get("activity_count_180d")),
            )
    return None


def _build_notification_load(dataset: IngestedDataset, user_id: str) -> NotificationLoad:
    """Deterministically select the user's latest daily_notification_summary
    date and aggregate (sum) every row sharing that date. "Latest" is the
    maximum `date` string among this user's own rows (ISO `YYYY-MM-DD`
    sorts correctly as a string) -- never the current wall-clock date."""
    user_rows = [row for row in dataset["daily_notification_summary"].rows if row.get("user_id") == user_id]
    if not user_rows:
        return NotificationLoad(latest_date=None, notifications_sent=None, notifications_dismissed=None)

    dated_rows = [row for row in user_rows if row.get("date") is not None]
    if not dated_rows:
        return NotificationLoad(latest_date=None, notifications_sent=None, notifications_dismissed=None)

    dates: list[str] = [row["date"] for row in dated_rows if row["date"] is not None]
    latest_date = max(dates)
    matching = [row for row in dated_rows if row["date"] == latest_date]
    sent = sum(_parse_int(row.get("notifications_sent")) or 0 for row in matching)
    dismissed = sum(_parse_int(row.get("notifications_dismissed")) or 0 for row in matching)
    return NotificationLoad(
        latest_date=latest_date,
        notifications_sent=sent,
        notifications_dismissed=dismissed,
    )


def _relevance_rank(
    row: Mapping[str, str | None],
    conversation_type: str | None,
    group_id: str | None,
    business_id: str | None,
    sender_user_id: str | None,
) -> int:
    """Lower rank sorts first. Relevance-first ordering: prefer matching
    group for group messages, matching business for business messages,
    then matching sender where available. Rows meeting the conversation's
    own primary relation get rank 0; a matching sender gets rank 1;
    everything else (same user only) gets rank 2."""
    if conversation_type == "group" and group_id is not None and row.get("group_id") == group_id:
        return 0
    if conversation_type == "business" and business_id is not None and row.get("business_id") == business_id:
        return 0
    if sender_user_id is not None and row.get("sender_user_id") == sender_user_id:
        return 1
    return 2


def _select_evidence_rows(
    dataset: IngestedDataset,
    user_id: str,
    conversation_type: str | None,
    group_id: str | None,
    business_id: str | None,
    sender_user_id: str | None,
) -> list[Mapping[str, str | None]]:
    candidates = [
        row
        for row in dataset["message_history"].rows
        if row.get("user_id") == user_id and row.get("message_id") is not None
    ]
    if not candidates:
        return []

    ranked = [
        (_relevance_rank(row, conversation_type, group_id, business_id, sender_user_id), row)
        for row in candidates
    ]
    # Relevance-first filtering: use only the single best (lowest-numbered)
    # tier that has at least one match, rather than blending across tiers
    # to fill the cap. E.g. for a group message, if any same-group history
    # exists, sender-only or same-user-only history is not mixed in.
    best_rank = min(rank for rank, _ in ranked)
    best_tier = [row for rank, row in ranked if rank == best_rank]

    def sort_key(row: Mapping[str, str | None]) -> tuple[str, str]:
        created_at = row.get("created_at") or ""
        message_id = row.get("message_id") or ""
        # created_at descending (most recent first); message_id ascending
        # as the final explicit tie-breaker.
        return (_descending(created_at), message_id)

    ordered = sorted(best_tier, key=sort_key)
    return ordered[:_MAX_EVIDENCE]


class _descending(str):
    """Wraps a string so ascending sort on it yields descending order,
    without pulling in a custom comparator or reversing a multi-key sort."""

    def __lt__(self, other: object) -> bool:
        return str(self) > str(other)

    def __gt__(self, other: object) -> bool:
        return str(self) < str(other)

    def __le__(self, other: object) -> bool:
        return str(self) >= str(other)

    def __ge__(self, other: object) -> bool:
        return str(self) <= str(other)


def _build_evidence_signals(
    dataset: IngestedDataset, evidence_rows: list[Mapping[str, str | None]]
) -> tuple[EvidenceSignal, ...]:
    events_by_message_id: dict[str, Mapping[str, str | None]] = {}
    for row in dataset["message_events"].rows:
        message_id = row.get("message_id")
        if message_id is not None:
            events_by_message_id[message_id] = row

    signals = []
    for row in evidence_rows:
        message_id = row["message_id"]
        assert message_id is not None
        event_row = events_by_message_id.get(message_id)
        signals.append(
            EvidenceSignal(
                message_id=message_id,
                opened=None if event_row is None else _truthy(event_row.get("message_opened")),
                replied=None if event_row is None else _truthy(event_row.get("message_replied")),
                reported=None if event_row is None else _truthy(event_row.get("message_reported")),
            )
        )
    return tuple(signals)


def assemble_context(dataset: IngestedDataset, message_id: str) -> AssembledContext:
    """Assemble deterministic, read-only context for one validated incoming
    message from `dataset`.

    `message_id` must reference an existing row in `messages.csv` (the
    incoming `msg_###` namespace); any other identifier -- unknown, or a
    historical `message_####` evidence id -- raises `ContextError`. This
    function never decides a routing action or message type, and never
    mutates `dataset`.
    """
    row = _find_message_row(dataset, message_id)

    user_id = row.get("user_id")
    if user_id is None:
        raise ContextError(
            f"messages.csv row for {message_id!r} has no user_id; context "
            "assembly requires a known message user"
        )
    conversation_type = row.get("conversation_type")
    group_id = row.get("group_id")
    business_id = row.get("business_id")
    sender_user_id = row.get("sender_user_id")
    message_text = row.get("message_text") or ""
    created_at = row.get("created_at")

    base = MessageContext(
        message_id=message_id,
        message_text=message_text,
        sender_id=sender_user_id or user_id or "",
    )

    group_signal = _build_group_signal(dataset, user_id, group_id) if conversation_type == "group" else None
    business_signal = (
        _build_business_signal(dataset, business_id) if conversation_type == "business" else None
    )
    relationship_signal = _build_relationship_signal(dataset, user_id, business_id, created_at)

    user_dnd_window = None
    for user_row in dataset["users"].rows:
        if user_row.get("user_id") == user_id:
            user_dnd_window = user_row.get("do_not_disturb_window")
            break

    notification_load = _build_notification_load(dataset, user_id)

    evidence_rows = _select_evidence_rows(
        dataset, user_id, conversation_type, group_id, business_id, sender_user_id
    )
    evidence_signals = _build_evidence_signals(dataset, evidence_rows)
    evidence_message_ids = (
        _NO_EVIDENCE
        if not evidence_rows
        else ";".join(row["message_id"] for row in evidence_rows if row["message_id"] is not None)
    )

    return AssembledContext(
        base=base,
        message_id=message_id,
        user_id=user_id,
        conversation_type=conversation_type,
        group_id=group_id,
        business_id=business_id,
        sender_user_id=sender_user_id,
        group=group_signal,
        business=business_signal,
        relationship=relationship_signal,
        user_dnd_window=user_dnd_window,
        notification_load=notification_load,
        evidence=evidence_signals,
        evidence_message_ids=evidence_message_ids,
    )
