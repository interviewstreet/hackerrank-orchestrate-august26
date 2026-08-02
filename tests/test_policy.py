"""Behavior-based tests for deterministic message context assembly.

These tests exercise `code/router/context.py` through its public API only:
`assemble_context(dataset, message_id)`. They build a synthetic, ingested
`IngestedDataset` from temporary fixture CSVs (via `router.ingestion`) and
assert on the typed, immutable `AssembledContext` result returned for one
incoming message at a time.

No routing/classification/policy scoring, output-record creation, or
provider/media/network behavior is exercised here — context assembly only.
All CSV text used is synthetic fixture data, not the real dataset/ corpus.
"""

import pytest

from router.context import (
    AssembledContext,
    BusinessSignal,
    ContextError,
    EvidenceSignal,
    GroupSignal,
    NotificationLoad,
    RelationshipSignal,
    assemble_context,
)
from router.ingestion import ingest_dataset
from router.models import ALLOWED_ACTIONS, ALLOWED_MESSAGE_TYPES, InternalAssessment, MessageContext

# ---------------------------------------------------------------------------
# Synthetic fixture corpus
# ---------------------------------------------------------------------------
#
# Scenario summary (all user/group/business/message ids are synthetic):
#
# - u_001 is a member of group_001 and has MUTED it (group_muted_by_user=1).
# - u_002 is a member of group_001 and has NOT muted it.
# - business_001 is verified with official_domain == domain_used_by_sender
#   (no mismatch).
# - business_002 is NOT verified and official_domain != domain_used_by_sender
#   (mismatch).
# - u_001 has a recent, promotions-allowed relationship with business_001
#   (last_activity_at close to the msg_002 created_at).
# - u_001 has an old, promotions-opted-out relationship with business_002.
# - u_001's daily_notification_summary has two rows on the same (latest)
#   date, to exercise deterministic same-day aggregation, plus an older row
#   that must be ignored by "latest date" selection.
# - message_history has several u_001 rows: some in group_001, some with
#   business_001, some personal from u_002, so relevance-first selection
#   can be exercised per message.
# - message_events has rows for some (not all) of those history ids, to
#   exercise the event-derived evidence summary and its absence.
# - u_003 has no message_history rows at all, to exercise the "none"
#   evidence case.

_MESSAGES_CSV = (
    "message_id,user_id,conversation_type,group_id,business_id,"
    "sender_user_id,created_at,message_text,media_type,media_id,"
    "forwarded_count\n"
    "msg_001,u_001,group,group_001,,u_002,2026-07-20 09:00,group hello,,,0\n"
    "msg_002,u_001,business,,business_001,,2026-07-20 12:00,biz hello,,,0\n"
    "msg_003,u_001,personal,,,u_002,2026-07-20 15:00,personal hello,,,0\n"
    "msg_004,u_003,personal,,,u_002,2026-07-20 15:00,no history yet,,,0\n"
    "msg_005,u_001,business,,business_002,,2026-07-20 16:00,mismatch biz,,,0\n"
    "msg_006,u_001,business,,business_003,,2026-07-20 16:00,far past no optout,,,0\n"
    "msg_007,u_001,business,,business_004,,2026-07-20 16:00,recent with optout,,,0\n"
    "msg_008,u_001,business,,business_005,,2099-01-31 10:00,future anchor,,,0\n"
    "msg_009,u_001,business,,business_006,,2026-07-20 10:00,future activity,,,0\n"
    "msg_010,u_001,business,,business_007,,2026-07-20 10:00,unparseable activity,,,0\n"
    # msg_011: last_activity_at is exactly 180 days 0 hours before this
    # message's own created_at (2026-07-20 10:00) -- the inclusive
    # boundary of the 180-day recency window -- must be recent.
    "msg_011,u_001,business,,business_008,,2026-07-20 10:00,"
    "exact 180 day boundary,,,0\n"
    # msg_012: last_activity_at is exactly 180 days 23 hours before this
    # message's own created_at (2026-07-20 10:00) -- one fractional day
    # past the inclusive 180-day window -- must NOT be recent, even
    # though truncating to whole days alone would make it look like
    # exactly 180 days.
    "msg_012,u_001,business,,business_009,,2026-07-20 10:00,"
    "180 day plus 23 hour boundary,,,0\n"
)

_USERS_CSV = (
    "user_id,do_not_disturb_window,messages_opened_30d,"
    "messages_replied_30d,notifications_dismissed_30d,"
    "messages_reported_30d\n"
    "u_001,22:00-07:00,45,8,14,2\n"
    "u_002,23:00-08:00,52,11,19,4\n"
    "u_003,00:00-06:00,5,1,0,0\n"
)

_GROUPS_CSV = (
    "group_id,group_name,group_type,member_count,admin_count,"
    "created_at,messages_30d\n"
    "group_001,Family,family,5,1,2023-01-01,10\n"
)

_GROUP_MEMBERS_CSV = (
    "group_id,user_id,role,joined_at,messages_sent_30d,"
    "messages_read_30d,replies_sent_30d,notifications_dismissed_30d,"
    "group_muted_by_user\n"
    "group_001,u_001,member,2023-01-01,2,2,0,4,1\n"
    "group_001,u_002,member,2023-01-01,2,2,0,4,0\n"
)

_BUSINESS_ACCOUNTS_CSV = (
    "business_id,display_name,brand_name,category,verified,"
    "official_domain,domain_used_by_sender,account_age_days,"
    "messages_sent_30d,user_reports_30d,"
    "domain_used_by_sender_age_days\n"
    "business_001,Acme,Acme,ecommerce_delivery,1,acme.com,acme.com,"
    "900,100,1,800\n"
    "business_002,Scammy,Scammy,ecommerce_delivery,0,acme.com,"
    "acme-secure.ru,10,5,20,2\n"
)

_USER_BUSINESS_HISTORY_CSV = (
    "user_id,business_id,why_user_knows_account,last_activity_at,"
    "allows_promotions,promotions_opted_out_at,activity_count_180d,"
    "messages_opened_30d,messages_dismissed_30d,messages_replied_30d,"
    "last_reply_at\n"
    "u_001,business_001,recent_purchase,2026-07-19 10:00,1,,5,3,1,2,"
    "2026-07-19 10:00\n"
    "u_001,business_002,old_signup,2026-01-01 10:00,0,2026-01-15 10:00,"
    "1,0,0,0,\n"
    # msg_006: far-past last_activity_at (~200 days before its message's
    # created_at 2026-07-20 16:00), no opt-out at all -- must still be
    # not recent, proving recency is judged on elapsed time alone.
    "u_001,business_003,far_past_no_optout,2026-01-01 10:00,1,,1,0,0,0,\n"
    # msg_007: genuinely recent last_activity_at (1 day before its
    # message's created_at 2026-07-20 16:00) but with an opt-out on
    # file -- must still be recent; opt-out only affects allows_promotions.
    "u_001,business_004,recent_with_optout,2026-07-19 10:00,0,"
    "2026-01-15 10:00,5,0,0,0,\n"
    # msg_008: year-2099 anchor, ~31 days before its message's own
    # created_at (2099-01-31 10:00) -- inside the 180-day window relative
    # to the incoming message, but wildly "old" relative to real
    # wall-clock time, proving the anchor is the message, not now().
    "u_001,business_005,anchor_not_wall_clock,2098-12-31 10:00,1,,5,0,0,"
    "0,\n"
    # msg_009: last_activity_at is 1 day *after* its message's own
    # created_at (2026-07-20 10:00) -- a future activity relative to the
    # incoming message must not be recent.
    "u_001,business_006,future_activity,2026-07-21 10:00,1,,5,0,0,0,\n"
    # msg_010: unparseable last_activity_at -- must fail safe to False,
    # never raise and never be treated as recent.
    "u_001,business_007,unparseable_activity,not-a-timestamp,1,,5,0,0,"
    "0,\n"
    # msg_011: last_activity_at is exactly 180 days 0 hours before its
    # message's own created_at (2026-07-20 10:00 - 180 days = 2026-01-21
    # 10:00) -- the inclusive boundary of the 180-day recency window --
    # must be recent (full-timedelta precision, no truncation).
    "u_001,business_008,exact_180_day_boundary,2026-01-21 10:00,1,,5,0,0,"
    "0,\n"
    # msg_012: last_activity_at is exactly 180 days 23 hours before its
    # message's own created_at (2026-07-20 10:00 - 180d23h = 2026-01-20
    # 11:00) -- one fractional day past the inclusive 180-day window --
    # must NOT be recent. Truncating the elapsed duration to whole days
    # (`.days`) would wrongly report this as exactly 180 days and thus
    # recent; only a full-timedelta comparison against
    # timedelta(days=180) correctly rejects it.
    "u_001,business_009,180_day_plus_23_hour_boundary,2026-01-20 11:00,1,,"
    "5,0,0,0,\n"
)

_MESSAGE_HISTORY_CSV = (
    "message_id,user_id,conversation_type,group_id,business_id,"
    "sender_user_id,created_at,message_text,media_type,media_id,"
    "forwarded_count\n"
    "message_0001,u_001,group,group_001,,u_002,2026-07-10 09:00,"
    "older group message,,,0\n"
    "message_0002,u_001,group,group_001,,u_002,2026-07-15 09:00,"
    "newer group message,,,0\n"
    "message_0003,u_001,business,,business_001,,2026-07-12 12:00,"
    "older biz message,,,0\n"
    "message_0004,u_001,personal,,,u_002,2026-07-05 15:00,"
    "old personal message,,,0\n"
    "message_0005,u_001,personal,,,u_009,2026-07-18 15:00,"
    "personal from different sender,,,0\n"
)

_MESSAGE_EVENTS_CSV = (
    "user_id,message_id,message_opened,message_replied,"
    "reaction_time_minutes,notification_dismissed,"
    "muted_after_message,message_reported\n"
    "u_001,message_0002,1,1,3,0,0,0\n"
    "u_001,message_0003,1,0,,1,0,1\n"
)

_IMAGES_CSV = "image_id,file_path\n"
_VOICE_NOTES_CSV = "voice_note_id,file_path\n"

_DAILY_NOTIFICATION_SUMMARY_CSV = (
    "user_id,date,notifications_sent,notifications_dismissed\n"
    "u_001,2026-07-01,3,1\n"
    "u_001,2026-07-20,4,2\n"
    "u_001,2026-07-20,1,1\n"
    "u_002,2026-07-20,9,9\n"
)

_ALL_TABLES = {
    "messages.csv": _MESSAGES_CSV,
    "users.csv": _USERS_CSV,
    "groups.csv": _GROUPS_CSV,
    "group_members.csv": _GROUP_MEMBERS_CSV,
    "business_accounts.csv": _BUSINESS_ACCOUNTS_CSV,
    "user_business_history.csv": _USER_BUSINESS_HISTORY_CSV,
    "message_history.csv": _MESSAGE_HISTORY_CSV,
    "message_events.csv": _MESSAGE_EVENTS_CSV,
    "images.csv": _IMAGES_CSV,
    "voice_notes.csv": _VOICE_NOTES_CSV,
    "daily_notification_summary.csv": _DAILY_NOTIFICATION_SUMMARY_CSV,
}


def _write_dataset(tmp_path, overrides=None):
    contents = dict(_ALL_TABLES)
    if overrides:
        contents.update(overrides)
    for filename, text in contents.items():
        (tmp_path / filename).write_text(text, encoding="utf-8")
    return ingest_dataset(tmp_path)


@pytest.fixture
def dataset(tmp_path):
    return _write_dataset(tmp_path)


# ---------------------------------------------------------------------------
# Base contract: wraps (not replaces) MessageContext, preserves source IDs
# ---------------------------------------------------------------------------


def test_assemble_context_returns_immutable_typed_result(dataset):
    context = assemble_context(dataset, "msg_001")
    assert isinstance(context, AssembledContext)
    with pytest.raises(Exception):
        context.message_id = "msg_999"  # frozen dataclass


def test_assemble_context_wraps_a_real_message_context_base(dataset):
    context = assemble_context(dataset, "msg_001")
    assert isinstance(context.base, MessageContext)
    assert context.base.message_id == "msg_001"
    assert context.base.message_text == "group hello"


def test_assemble_context_preserves_source_ids(dataset):
    context = assemble_context(dataset, "msg_001")
    assert context.message_id == "msg_001"
    assert context.user_id == "u_001"
    assert context.conversation_type == "group"
    assert context.group_id == "group_001"
    assert context.business_id is None
    assert context.sender_user_id == "u_002"


# ---------------------------------------------------------------------------
# Group membership and mute state
# ---------------------------------------------------------------------------


def test_assemble_context_reports_group_membership_and_muted_state(dataset):
    context = assemble_context(dataset, "msg_001")
    assert context.group is not None
    assert context.group.group_id == "group_001"
    assert context.group.is_member is True
    assert context.group.muted_by_user is True


def test_assemble_context_reports_group_signal_none_for_non_group_message(dataset):
    context = assemble_context(dataset, "msg_002")
    assert context.group is None


# ---------------------------------------------------------------------------
# Business verification and official-vs-sender-domain mismatch
# ---------------------------------------------------------------------------


def test_assemble_context_reports_verified_business_with_no_domain_mismatch(dataset):
    context = assemble_context(dataset, "msg_002")
    assert context.business is not None
    assert context.business.business_id == "business_001"
    assert context.business.verified is True
    assert context.business.domain_mismatch is False


def test_assemble_context_reports_unverified_business_with_domain_mismatch(dataset):
    context = assemble_context(dataset, "msg_005")
    assert context.business is not None
    assert context.business.business_id == "business_002"
    assert context.business.verified is False
    assert context.business.domain_mismatch is True


def test_assemble_context_reports_business_signal_none_for_non_business_message(dataset):
    context = assemble_context(dataset, "msg_001")
    assert context.business is None


# ---------------------------------------------------------------------------
# Promotion consent and relationship recency/activity
# ---------------------------------------------------------------------------


def test_assemble_context_reports_promotion_consent_and_recent_relationship(dataset):
    context = assemble_context(dataset, "msg_002")
    assert context.relationship is not None
    assert context.relationship.business_id == "business_001"
    assert context.relationship.allows_promotions is True
    assert context.relationship.is_recent is True
    assert context.relationship.last_activity_at == "2026-07-19 10:00"


def test_assemble_context_reports_old_relationship_as_not_recent_and_no_consent(dataset):
    # business_002's last_activity_at (2026-01-01 10:00) is ~200 days before
    # msg_005's own created_at (2026-07-20 16:00) -- past the 180-day
    # recency window -- and separately has no promotion consent.
    context = assemble_context(dataset, "msg_005")
    assert context.relationship is not None
    assert context.relationship.allows_promotions is False
    assert context.relationship.is_recent is False


def test_assemble_context_reports_relationship_none_when_no_history_row(dataset):
    context = assemble_context(dataset, "msg_004")
    assert context.relationship is None


def test_assemble_context_far_past_activity_with_no_optout_is_not_recent(dataset):
    """Recency must be judged strictly on elapsed time, not on the presence
    or absence of an opt-out. A far-past last_activity_at with promotions
    still allowed (no opt-out at all) must still be reported as not recent,
    proving is_recent is never a stand-in for "no opt-out"."""
    context = assemble_context(dataset, "msg_006")
    assert context.relationship is not None
    assert context.relationship.allows_promotions is True
    assert context.relationship.is_recent is False


def test_assemble_context_recent_activity_with_optout_is_still_recent(dataset):
    """Consent and recency are independent signals. A genuinely recent
    last_activity_at must be reported as recent even though the user has
    opted out of promotions -- opt-out must only affect allows_promotions,
    never is_recent."""
    context = assemble_context(dataset, "msg_007")
    assert context.relationship is not None
    assert context.relationship.allows_promotions is False
    assert context.relationship.is_recent is True


def test_assemble_context_recency_anchor_is_incoming_message_created_at_not_wall_clock(dataset):
    """The recency comparison must use the incoming message's own
    created_at as the anchor, never the real wall-clock date. Both the
    message's created_at and the relationship's last_activity_at here are
    set far from the real current date (year 2099), roughly 31 days apart
    -- inside the 180-day window relative to each other. If the
    implementation used real wall-clock "now" instead, this activity would
    look wildly out of range (thousands of days away) and the assertion
    below would fail regardless of when this test actually runs."""
    context = assemble_context(dataset, "msg_008")
    assert context.relationship is not None
    assert context.relationship.is_recent is True


def test_assemble_context_future_last_activity_relative_to_incoming_is_not_recent(dataset):
    """A last_activity_at that is *after* the incoming message's own
    created_at is not a valid "recent past activity" and must not be
    reported as recent, even though it is close in time."""
    context = assemble_context(dataset, "msg_009")
    assert context.relationship is not None
    assert context.relationship.is_recent is False


def test_assemble_context_unparseable_last_activity_is_not_recent(dataset):
    """A malformed/unparseable last_activity_at must fail safe: is_recent
    is deterministically False, never an exception and never True."""
    context = assemble_context(dataset, "msg_010")
    assert context.relationship is not None
    assert context.relationship.is_recent is False


def test_assemble_context_exact_180_day_boundary_is_recent(dataset):
    """last_activity_at exactly 180 days 0 hours before the incoming
    message's own created_at is the inclusive edge of the 180-day
    recency window and must be reported as recent."""
    context = assemble_context(dataset, "msg_011")
    assert context.relationship is not None
    assert context.relationship.is_recent is True


def test_assemble_context_180_days_plus_hours_is_not_recent(dataset):
    """last_activity_at exactly 180 days 23 hours before the incoming
    message's own created_at is one fractional day past the inclusive
    180-day recency window and must NOT be reported as recent. A
    day-truncating comparison (`.days <= 180`) would wrongly treat this
    as exactly 180 elapsed days and report it as recent; only a full
    timedelta comparison correctly distinguishes 180d0h from
    180d23h."""
    context = assemble_context(dataset, "msg_012")
    assert context.relationship is not None
    assert context.relationship.is_recent is False


# ---------------------------------------------------------------------------
# DND signal and deterministic notification-load selection
# ---------------------------------------------------------------------------


def test_assemble_context_reports_user_dnd_window(dataset):
    context = assemble_context(dataset, "msg_001")
    assert context.user_dnd_window == "22:00-07:00"


def test_assemble_context_notification_load_selects_latest_date_and_aggregates_ties(dataset):
    context = assemble_context(dataset, "msg_001")
    load = context.notification_load
    # Two rows share the latest date (2026-07-20); an older row
    # (2026-07-01) must be excluded from the aggregate.
    assert load.latest_date == "2026-07-20"
    assert load.notifications_sent == 5
    assert load.notifications_dismissed == 3


def test_assemble_context_notification_load_is_none_when_user_has_no_rows(dataset):
    context = assemble_context(dataset, "msg_004")
    load = context.notification_load
    assert load.latest_date is None
    assert load.notifications_sent is None
    assert load.notifications_dismissed is None


# ---------------------------------------------------------------------------
# Relevant historical evidence selection (relevance-first, deterministic)
# ---------------------------------------------------------------------------


def test_assemble_context_prefers_matching_group_history_sorted_and_capped(dataset):
    context = assemble_context(dataset, "msg_001")
    # Both message_0001 and message_0002 are in group_001 for u_001; the
    # more recent one (message_0002, 2026-07-15) must sort first.
    assert context.evidence_message_ids == "message_0002;message_0001"


def test_assemble_context_prefers_matching_business_history(dataset):
    context = assemble_context(dataset, "msg_002")
    assert context.evidence_message_ids == "message_0003"


def test_assemble_context_prefers_matching_sender_history_for_personal_messages(dataset):
    context = assemble_context(dataset, "msg_003")
    # sender_user_id=u_002 matches message_0001/message_0002/message_0004
    # (all sender u_002); message_0005's sender is u_009 and must be
    # excluded by sender-preference even though it is more recent.
    assert context.evidence_message_ids == "message_0002;message_0001;message_0004"


def test_assemble_context_reports_none_evidence_when_user_has_no_history(dataset):
    context = assemble_context(dataset, "msg_004")
    assert context.evidence_message_ids == "none"
    assert context.evidence == ()


# ---------------------------------------------------------------------------
# Event-derived summary signals for selected historical evidence
# ---------------------------------------------------------------------------


def test_assemble_context_evidence_carries_event_derived_summary_not_raw_rows(dataset):
    context = assemble_context(dataset, "msg_002")
    assert len(context.evidence) == 1
    signal = context.evidence[0]
    assert signal.message_id == "message_0003"
    assert signal.opened is True
    assert signal.replied is False
    assert signal.reported is True
    # No message_text/media attribute must exist on the evidence signal.
    assert not hasattr(signal, "message_text")
    assert not hasattr(signal, "media_type")


def test_assemble_context_evidence_signal_has_none_fields_when_no_event_row(dataset):
    context = assemble_context(dataset, "msg_001")
    by_id = {signal.message_id: signal for signal in context.evidence}
    # message_0001 has no message_events.csv row.
    assert by_id["message_0001"].opened is None
    assert by_id["message_0001"].replied is None
    assert by_id["message_0001"].reported is None


# ---------------------------------------------------------------------------
# Unknown / non-incoming message identifier
# ---------------------------------------------------------------------------


def test_assemble_context_raises_context_error_for_unknown_message_id(dataset):
    with pytest.raises(ContextError):
        assemble_context(dataset, "msg_999")


def test_assemble_context_raises_context_error_for_historical_style_id(dataset):
    """A historical `message_####` id is never an incoming message and must
    raise the same context-specific error, not a bare KeyError/ValueError."""
    with pytest.raises(ContextError):
        assemble_context(dataset, "message_0001")


# ---------------------------------------------------------------------------
# Task 5: deterministic classification + configurable personalized policy
#
# These tests exercise `router.classification` and `router.policy` through
# their public evaluator API only: `evaluate_context(context, policy=None)`.
# They build synthetic, typed `AssembledContext` values directly (no CSV
# fixtures, no real dataset/ corpus, no solved sample_messages.csv labels)
# so every scenario below is fully deterministic and self-contained.
# ---------------------------------------------------------------------------

from router.classification import classify_signals  # noqa: E402
from router.policy import (  # noqa: E402
    DEFAULT_POLICY,
    Policy,
    PolicyError,
    UserOverride,
    evaluate_context,
    load_policy_mapping,
)

_NO_EVIDENCE = "none"


def _notification_load(sent=None, dismissed=None, latest_date=None):
    return NotificationLoad(
        latest_date=latest_date, notifications_sent=sent, notifications_dismissed=dismissed
    )


def _base_context(
    message_id="msg_001",
    message_text="hello",
    sender_id="u_002",
    user_id="u_001",
    conversation_type="personal",
    group_id=None,
    business_id=None,
    sender_user_id="u_002",
    group=None,
    business=None,
    relationship=None,
    user_dnd_window=None,
    notification_load=None,
    evidence=(),
    evidence_message_ids=_NO_EVIDENCE,
):
    return AssembledContext(
        base=MessageContext(
            message_id=message_id,
            message_text=message_text,
            sender_id=sender_id,
        ),
        message_id=message_id,
        user_id=user_id,
        conversation_type=conversation_type,
        group_id=group_id,
        business_id=business_id,
        sender_user_id=sender_user_id,
        group=group,
        business=business,
        relationship=relationship,
        user_dnd_window=user_dnd_window,
        notification_load=notification_load or _notification_load(),
        evidence=evidence,
        evidence_message_ids=evidence_message_ids,
    )


# ---------------------------------------------------------------------------
# (a) high-risk domain mismatch / report pattern => scam/spam + mute
# ---------------------------------------------------------------------------


def test_scam_pattern_business_domain_mismatch_unverified_yields_scam_and_mute():
    context = _base_context(
        message_text="Scan this QR and pay the clearance amount immediately or your account will be blocked",
        conversation_type="business",
        business_id="business_666",
        business=BusinessSignal(business_id="business_666", verified=False, domain_mismatch=True),
        evidence=(
            EvidenceSignal(message_id="message_0100", opened=True, replied=False, reported=True),
        ),
        evidence_message_ids="message_0100",
    )
    assessment = evaluate_context(context)
    assert isinstance(assessment, InternalAssessment)
    assert assessment.message_type in {"scam", "spam"}
    assert assessment.action == "mute"
    assert assessment.evidence_message_ids == "message_0100"


def test_reported_history_pattern_yields_mute_even_without_domain_mismatch():
    context = _base_context(
        message_text="Congratulations, you have been selected for a reward, click to claim now",
        evidence=(
            EvidenceSignal(message_id="message_0200", opened=True, replied=False, reported=True),
        ),
        evidence_message_ids="message_0200",
    )
    assessment = evaluate_context(context)
    assert assessment.message_type in {"scam", "spam"}
    assert assessment.action == "mute"


# ---------------------------------------------------------------------------
# (b) trusted transaction/payment/business context => appropriate allowed
# payment/business_update type, not muted
# ---------------------------------------------------------------------------


def test_trusted_verified_business_payment_context_is_notify_or_digest_payment():
    context = _base_context(
        message_text="Your order #4821 payment of $58.00 has been confirmed, receipt attached",
        conversation_type="business",
        business_id="business_001",
        business=BusinessSignal(business_id="business_001", verified=True, domain_mismatch=False),
        relationship=RelationshipSignal(
            business_id="business_001",
            allows_promotions=True,
            is_recent=True,
            last_activity_at="2026-07-19 10:00",
            activity_count_180d=5,
        ),
    )
    assessment = evaluate_context(context)
    assert assessment.message_type in {"payment", "business_update"}
    assert assessment.action in {"notify", "digest"}


def test_trusted_verified_business_general_update_is_business_update_type():
    context = _base_context(
        message_text="Your package has shipped and will arrive by Friday",
        conversation_type="business",
        business_id="business_001",
        business=BusinessSignal(business_id="business_001", verified=True, domain_mismatch=False),
        relationship=RelationshipSignal(
            business_id="business_001",
            allows_promotions=True,
            is_recent=True,
            last_activity_at="2026-07-19 10:00",
            activity_count_180d=5,
        ),
    )
    assessment = evaluate_context(context)
    assert assessment.message_type == "business_update"
    assert assessment.action in {"notify", "digest"}


# ---------------------------------------------------------------------------
# (c) explicit promotion opt-out lowers promotional priority
# (digest/mute rather than notify) vs. an otherwise comparable opted-in case
# ---------------------------------------------------------------------------


def test_promotion_opt_out_lowers_priority_versus_opted_in_comparable_case():
    promo_text = "Flash sale this weekend, 20% off everything in store"

    opted_in_context = _base_context(
        message_text=promo_text,
        conversation_type="business",
        business_id="business_010",
        business=BusinessSignal(business_id="business_010", verified=True, domain_mismatch=False),
        relationship=RelationshipSignal(
            business_id="business_010",
            allows_promotions=True,
            is_recent=True,
            last_activity_at="2026-07-19 10:00",
            activity_count_180d=5,
        ),
    )
    opted_out_context = _base_context(
        message_text=promo_text,
        conversation_type="business",
        business_id="business_010",
        business=BusinessSignal(business_id="business_010", verified=True, domain_mismatch=False),
        relationship=RelationshipSignal(
            business_id="business_010",
            allows_promotions=False,
            is_recent=True,
            last_activity_at="2026-07-19 10:00",
            activity_count_180d=5,
        ),
    )

    opted_in = evaluate_context(opted_in_context)
    opted_out = evaluate_context(opted_out_context)

    assert opted_in.message_type == "promotion"
    assert opted_out.message_type == "promotion"
    _rank = {"mute": 0, "digest": 1, "notify": 2}
    assert _rank[opted_out.action] < _rank[opted_in.action]
    assert opted_out.action in {"digest", "mute"}


# ---------------------------------------------------------------------------
# (d) group mute and DND affect action but do not blindly override genuine
# high urgency
# ---------------------------------------------------------------------------


def test_muted_group_low_urgency_message_is_muted_or_digested():
    context = _base_context(
        message_text="lol nice one",
        conversation_type="group",
        group_id="group_050",
        group=GroupSignal(group_id="group_050", is_member=True, muted_by_user=True),
    )
    assessment = evaluate_context(context)
    assert assessment.action in {"mute", "digest"}


def test_muted_group_genuine_urgent_message_still_notifies():
    context = _base_context(
        message_text="URGENT: there has been an accident, please call me back right now",
        conversation_type="group",
        group_id="group_050",
        group=GroupSignal(group_id="group_050", is_member=True, muted_by_user=True),
    )
    assessment = evaluate_context(context)
    assert assessment.message_type == "urgent"
    assert assessment.action == "notify"


def test_dnd_window_present_low_urgency_message_is_not_notify():
    context = _base_context(
        message_text="see you tomorrow",
        user_dnd_window="22:00-07:00",
    )
    assessment = evaluate_context(context)
    assert assessment.action in {"digest", "mute"}


def test_dnd_window_present_genuine_urgent_message_still_notifies():
    context = _base_context(
        message_text="URGENT: please call me back immediately, emergency",
        user_dnd_window="22:00-07:00",
    )
    assessment = evaluate_context(context)
    assert assessment.message_type == "urgent"
    assert assessment.action == "notify"


# ---------------------------------------------------------------------------
# (e) optional per-user override makes social/sports context notifyable for
# one user and digestible for another; only action varies, message_type
# stays within the allowed set
# ---------------------------------------------------------------------------


def test_per_user_override_varies_action_not_message_type():
    context = _base_context(
        message_text="Did you catch the match last night? What a finish!",
        user_id="u_777",
    )
    baseline = evaluate_context(context)

    policy_notify = Policy(
        default=DEFAULT_POLICY.default,
        user_overrides={"u_777": UserOverride(topics={"sports_social": "notify"})},
    )
    policy_digest = Policy(
        default=DEFAULT_POLICY.default,
        user_overrides={"u_777": UserOverride(topics={"sports_social": "digest"})},
    )

    assessment_notify = evaluate_context(context, policy=policy_notify)
    assessment_digest = evaluate_context(context, policy=policy_digest)

    assert assessment_notify.action == "notify"
    assert assessment_digest.action == "digest"
    assert assessment_notify.message_type in ALLOWED_MESSAGE_TYPES
    assert assessment_digest.message_type in ALLOWED_MESSAGE_TYPES
    assert assessment_notify.message_type == assessment_digest.message_type == baseline.message_type


def test_per_user_override_only_applies_to_named_user():
    context_other_user = _base_context(
        message_text="Did you catch the match last night? What a finish!",
        user_id="u_888",
    )
    policy_notify_for_777 = Policy(
        default=DEFAULT_POLICY.default,
        user_overrides={"u_777": UserOverride(topics={"sports_social": "notify"})},
    )
    assessment = evaluate_context(context_other_user, policy=policy_notify_for_777)
    baseline = evaluate_context(context_other_user)
    assert assessment.action == baseline.action


# ---------------------------------------------------------------------------
# (f) action-required is internal intent only, never a submission message
# type
# ---------------------------------------------------------------------------


def test_action_required_signal_never_becomes_output_message_type():
    context = _base_context(
        message_text="Can you please confirm by tomorrow whether you'll attend?",
    )
    assessment = evaluate_context(context)
    assert assessment.message_type != "action_required"
    assert assessment.message_type in ALLOWED_MESSAGE_TYPES


def test_classify_signals_action_required_is_intent_not_message_type():
    signals = classify_signals(_base_context(message_text="Please confirm ASAP whether you can come"))
    assert signals.action_required is True
    assert not hasattr(signals, "message_type")


# ---------------------------------------------------------------------------
# (g) every produced assessment's message_type/action is within the models
# allow-lists, across a representative sweep of scenarios
# ---------------------------------------------------------------------------


def test_all_scenarios_yield_allowed_action_and_message_type():
    scenarios = [
        _base_context(message_text="hi"),
        _base_context(message_text="URGENT call now emergency"),
        _base_context(
            message_text="pay now or be blocked",
            conversation_type="business",
            business_id="b1",
            business=BusinessSignal(business_id="b1", verified=False, domain_mismatch=True),
        ),
        _base_context(message_text="flash sale 20% off"),
        _base_context(
            message_text="reminder: dentist appointment tomorrow at 3pm",
        ),
        _base_context(message_text="fwd: forwarded message chain letter", ),
    ]
    for context in scenarios:
        assessment = evaluate_context(context)
        assert assessment.action in ALLOWED_ACTIONS
        assert assessment.message_type in ALLOWED_MESSAGE_TYPES
        assert 0 <= assessment.confidence <= 1


# ---------------------------------------------------------------------------
# (h) image/voice references cause no media-content inference; rationale
# states media content evaluation is deferred rather than inventing insight
# ---------------------------------------------------------------------------


def test_image_message_defers_media_content_and_does_not_invent_insight():
    context = _base_context(message_text="check this out")
    object.__setattr__(context.base, "media_type", "image") if hasattr(
        context.base, "media_type"
    ) else None
    signals = classify_signals(context, media_type="image", media_id="img_042")
    assert signals.media_content_available is False

    assessment = evaluate_context(context, media_type="image", media_id="img_042")
    assert "defer" in assessment.rationale.lower()
    assert "img_042" not in assessment.rationale
    # Must not fabricate any visual/OCR-derived claim.
    for banned in ("ocr", "detected object", "the image shows", "the picture shows"):
        assert banned not in assessment.rationale.lower()


def test_voice_message_defers_media_content_and_does_not_invent_insight():
    context = _base_context(message_text="")
    signals = classify_signals(context, media_type="voice", media_id="voice_007")
    assert signals.media_content_available is False

    assessment = evaluate_context(context, media_type="voice", media_id="voice_007")
    assert "defer" in assessment.rationale.lower()
    for banned in ("asr", "transcribed", "the audio says", "the recording says"):
        assert banned not in assessment.rationale.lower()


def test_no_media_reference_does_not_mention_deferred_media_evaluation():
    context = _base_context(message_text="just a normal text message")
    assessment = evaluate_context(context)
    assert "media content evaluation is deferred" not in assessment.rationale.lower()


# ---------------------------------------------------------------------------
# Rationale hygiene: no raw historical message text or fabricated evidence
# ---------------------------------------------------------------------------


def test_rationale_never_contains_evidence_message_id_of_incoming_message():
    context = _base_context(message_id="msg_042", message_text="hello there")
    assessment = evaluate_context(context)
    assert assessment.evidence_message_ids != "msg_042"
    if assessment.evidence_message_ids != _NO_EVIDENCE:
        for evidence_id in assessment.evidence_message_ids.split(";"):
            assert evidence_id.startswith("message_")


def test_rationale_is_concise_and_has_no_raw_history_text_leak():
    # `EvidenceSignal` (see `router.context`) intentionally carries only an
    # id plus derived booleans for a piece of historical evidence -- it has
    # no field for that historical message's own raw text/media. This
    # sentinel stands in for "what the historical message body actually
    # said": it is never constructed onto `EvidenceSignal`/`AssembledContext`
    # here, so `evaluate_context` has no way to legitimately surface it. Its
    # absence from the rationale is therefore a real behavior check, not a
    # tautology -- evidence *ids* may legitimately be mentioned, so this
    # test does not assert those are absent.
    historical_body_sentinel = "the quick brown fox jumps over the lazy dog at midnight"
    context = _base_context(
        message_text="ok",
        evidence=(
            EvidenceSignal(message_id="message_0300", opened=True, replied=True, reported=False),
        ),
        evidence_message_ids="message_0300",
    )
    assessment = evaluate_context(context)
    assert len(assessment.rationale) < 400
    assert "opened=True" not in assessment.rationale  # no raw field dumps
    assert historical_body_sentinel not in assessment.rationale


# ---------------------------------------------------------------------------
# Determinism: repeated evaluation of the same context is stable
# ---------------------------------------------------------------------------


def test_evaluate_context_is_deterministic_across_repeated_calls():
    context = _base_context(message_text="Are we still meeting at 5?")
    first = evaluate_context(context)
    second = evaluate_context(context)
    assert first == second


# ---------------------------------------------------------------------------
# Configurable policy: mapping/file-loading seam rejects invalid overrides
# ---------------------------------------------------------------------------


def test_load_policy_mapping_accepts_well_formed_mapping():
    policy = load_policy_mapping(
        {
            "user_overrides": {
                "u_777": {"topics": {"sports_social": "notify"}},
            }
        }
    )
    assert isinstance(policy, Policy)
    assert policy.user_overrides["u_777"].topics["sports_social"] == "notify"


def test_load_policy_mapping_rejects_unrecognized_action_value():
    with pytest.raises(PolicyError):
        load_policy_mapping(
            {
                "user_overrides": {
                    "u_777": {"topics": {"sports_social": "explode"}},
                }
            }
        )


def test_load_policy_mapping_rejects_unrecognized_top_level_key():
    with pytest.raises(PolicyError):
        load_policy_mapping({"totally_unknown_key": {}})


def test_load_policy_mapping_rejects_non_mapping_input():
    with pytest.raises(PolicyError):
        load_policy_mapping(["not", "a", "mapping"])


def test_default_policy_is_a_policy_instance_usable_without_override():
    assert isinstance(DEFAULT_POLICY, Policy)
    context = _base_context(message_text="hello")
    assessment = evaluate_context(context, policy=DEFAULT_POLICY)
    assert assessment.action in ALLOWED_ACTIONS


# ---------------------------------------------------------------------------
# Task 5 repair: unknown/misspelled override topics must be rejected, not
# silently accepted as dead overrides. `ALLOWED_TOPICS` (from
# `router.classification`) is the single canonical source of valid topic
# keys, reused by both the direct `UserOverride` construction path and the
# `load_policy_mapping` path.
# ---------------------------------------------------------------------------

from router.classification import ALLOWED_TOPICS  # noqa: E402


def test_allowed_topics_contains_every_topic_classify_topic_can_produce():
    # Every internal topic `_classify_topic` can return must be a member of
    # the canonical, public `ALLOWED_TOPICS` frozenset.
    expected = {
        "scam_pattern",
        "urgent",
        "payment",
        "promotion",
        "business_update",
        "forward",
        "event",
        "sports_social",
        "greeting",
        "general",
    }
    assert isinstance(ALLOWED_TOPICS, frozenset)
    assert ALLOWED_TOPICS == expected


def test_scam_pattern_topic_never_leaks_as_a_literal_output_message_type():
    """`scam_pattern` (an internal-only topic in
    `ALLOWED_TOPICS - ALLOWED_MESSAGE_TYPES`) must classify as
    `scam_pattern`, but `evaluate_context` must never surface that literal
    string as `message_type` -- it must resolve to a real, allowed
    terminal type (`scam` or `spam`)."""
    context = _base_context(
        message_text="Click here to claim your reward now, act immediately",
    )
    signals = classify_signals(context)
    assert signals.topic == "scam_pattern"

    assessment = evaluate_context(context)
    assert assessment.message_type in ALLOWED_MESSAGE_TYPES
    assert assessment.message_type != signals.topic
    assert assessment.message_type in {"scam", "spam"}


def test_sports_social_topic_never_leaks_as_a_literal_output_message_type():
    """`sports_social` is another internal-only topic. It must classify as
    `sports_social`, but the resulting `message_type` must be a real,
    allowed output type (e.g. `personal`), never the literal topic
    string."""
    context = _base_context(
        message_text="Did you catch the game last night? What a final score!",
    )
    signals = classify_signals(context)
    assert signals.topic == "sports_social"

    assessment = evaluate_context(context)
    assert assessment.message_type in ALLOWED_MESSAGE_TYPES
    assert assessment.message_type != signals.topic


def test_general_topic_never_leaks_as_a_literal_output_message_type():
    """`general` is the last internal-only topic (the catch-all). It must
    classify as `general`, but the resulting `message_type` must be a
    real, allowed output type derived from domain, never the literal
    topic string."""
    context = _base_context(
        message_text="Checking in about the weekend plans, no rush.",
    )
    signals = classify_signals(context)
    assert signals.topic == "general"

    assessment = evaluate_context(context)
    assert assessment.message_type in ALLOWED_MESSAGE_TYPES
    assert assessment.message_type != signals.topic


def test_direct_useroverride_rejects_unknown_topic_key():
    with pytest.raises(PolicyError):
        UserOverride(topics={"sportz_social": "notify"})  # misspelled topic


def test_direct_useroverride_rejects_typo_topic_key_with_clear_diagnostic():
    with pytest.raises(PolicyError) as excinfo:
        UserOverride(topics={"sprots_social": "notify"})
    message = str(excinfo.value)
    assert "sprots_social" in message
    assert "topic" in message.lower()


def test_direct_useroverride_accepts_valid_documented_topic():
    override = UserOverride(topics={"sports_social": "notify"})
    assert override.topics["sports_social"] == "notify"


def test_load_policy_mapping_rejects_unknown_topic_key():
    with pytest.raises(PolicyError):
        load_policy_mapping(
            {
                "user_overrides": {
                    "u_777": {"topics": {"sportz_social": "notify"}},
                }
            }
        )


def test_load_policy_mapping_rejects_typo_topic_key_with_clear_diagnostic():
    with pytest.raises(PolicyError) as excinfo:
        load_policy_mapping(
            {
                "user_overrides": {
                    "u_777": {"topics": {"sprots_social": "notify"}},
                }
            }
        )
    message = str(excinfo.value)
    assert "sprots_social" in message
    assert "topic" in message.lower()


def test_load_policy_mapping_still_accepts_valid_sports_social_topic():
    policy = load_policy_mapping(
        {
            "user_overrides": {
                "u_777": {"topics": {"sports_social": "notify"}},
            }
        }
    )
    assert policy.user_overrides["u_777"].topics["sports_social"] == "notify"


def test_valid_sports_social_override_still_changes_allowed_action_end_to_end():
    """Proves the topic-key validation does not break the existing,
    already-covered `sports_social` override behavior: a valid override
    for a real topic must still change which allowed action is chosen."""
    context = _base_context(
        message_text="Did you catch the match last night? What a finish!",
        user_id="u_999",
    )
    baseline = evaluate_context(context)

    policy = load_policy_mapping(
        {"user_overrides": {"u_999": {"topics": {"sports_social": "notify"}}}}
    )
    overridden = evaluate_context(context, policy=policy)

    assert overridden.action == "notify"
    assert overridden.message_type == baseline.message_type


def test_no_existing_evaluation_behavior_regresses_for_well_formed_policy():
    """A well-formed policy mapping with only valid topics must continue to
    evaluate exactly as before the topic-validation repair."""
    policy = load_policy_mapping(
        {
            "default": {"baseline_action": "notify"},
            "user_overrides": {
                "u_777": {"topics": {"sports_social": "notify", "greeting": "digest"}},
            },
        }
    )
    context = _base_context(message_text="hi", user_id="u_777")
    assessment = evaluate_context(context, policy=policy)
    assert assessment.action == "digest"
    assert assessment.message_type in ALLOWED_MESSAGE_TYPES
