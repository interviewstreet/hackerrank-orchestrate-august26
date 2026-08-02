"""Top-level per-message decision: wires features + risk signals + the rules
engine together, applies absolute safety overrides (scam/phishing always
mutes, regardless of sender trust) and the muted-group-but-urgent-mention
override, and produces the final reason text.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from features import sender_trust as st  # noqa: E402
from features import recipient_state as rs  # noqa: E402
from features import repetition as rep  # noqa: E402
from features import risk_signals as risk  # noqa: E402
from decision import rules_engine as engine  # noqa: E402

DIRECT_MENTION_RE = re.compile(r"@\w+", re.IGNORECASE)
DIRECT_ADDRESS_RE = re.compile(
    r"\b(can you|could you|please (call|reply|respond|confirm|check|share)|"
    r"need you to|are you|will you|let me know|call me)\b",
    re.IGNORECASE,
)


def _looks_like_direct_mention(text: str, user_row: dict) -> bool:
    if not text:
        return False
    return bool(DIRECT_MENTION_RE.search(text)) or bool(DIRECT_ADDRESS_RE.search(text))


def decide(
    msg: dict,
    text_for_analysis: str,
    bundle,
    evidence_ids: list,
) -> dict:
    """Compute the final decision dict for one message row.

    `text_for_analysis` is message_text, or OCR/ASR output for media
    messages, already resolved by the caller.
    """
    conversation_type = msg.get("conversation_type", "")
    user_row = bundle.get_user(msg.get("user_id"))
    business_row = bundle.get_business(msg.get("business_id"))
    group_row = bundle.get_group(msg.get("group_id"))
    sender_group_member = bundle.get_group_member(msg.get("group_id"), msg.get("sender_user_id"))
    recipient_group_member = bundle.get_group_member(msg.get("group_id"), msg.get("user_id"))
    ub_history = bundle.get_user_business_history(msg.get("user_id"), msg.get("business_id"))
    daily_row = bundle.get_daily_summary(msg.get("user_id"), (msg.get("created_at") or "")[:10])

    biz_trust = st.business_trust(business_row)
    grp_sender_trust = st.group_sender_trust(sender_group_member)
    engagement = rs.user_engagement_baseline(user_row)
    daily_state = rs.daily_load_state(daily_row)
    group_state = rs.group_recipient_state(recipient_group_member)
    quiet = rs.is_quiet_hours(user_row.get("do_not_disturb_window", ""), msg.get("created_at", ""))

    candidate_history = bundle.candidate_history_for_message(msg)
    repetition = rep.repetition_signal(text_for_analysis, candidate_history)

    try:
        forwarded_count = int(float(msg.get("forwarded_count") or 0))
    except (TypeError, ValueError):
        forwarded_count = 0
    injection_attempt = risk.prompt_injection_attempt(text_for_analysis)
    scam = risk.scam_signal(
        text_for_analysis,
        domain_mismatch=biz_trust.get("domain_mismatch", False),
        is_new_domain=biz_trust.get("is_new_domain", False),
        verified=biz_trust.get("verified", False),
    )
    spam = risk.spam_signal(
        text_for_analysis,
        forwarded_count,
        is_business=conversation_type == "business",
        verified=biz_trust.get("verified", False),
    )
    # if recipient has high report rate for marketing messages, treat promo as spam
    if engagement.get("report_rate", 0) >= 0.1 and spam.get("promo_language", False):
        spam["is_spam"] = True
    # treat promotional messages from unverified business senders as spam
    if conversation_type == "business" and spam.get("promo_language", False) and not biz_trust.get("verified", False):
        spam["is_spam"] = True

    # A message that tries to instruct the router is itself a strong scam/
    # manipulation signal, on top of whatever risk_signals already found.
    is_scam = scam["is_scam"] or (injection_attempt and not biz_trust.get("verified", False))

    message_type = engine.classify_message_type(
        text_for_analysis, conversation_type, is_scam, spam["is_spam"], forwarded_count
    )
    sender_history = bundle.history_by_sender_user.get(msg.get("sender_user_id") or "", [])
    sender_is_known = any(h.get("user_id") == msg.get("user_id") for h in sender_history)
    if message_type == "personal" and conversation_type == "personal" and not sender_is_known:
        message_type = "unknown"

    # (Previously) we would promote empty-voice messages to 'urgent'. That was
    # overly aggressive and caused false positives; keep direct_mention True but
    # avoid changing the message_type automatically here.

    direct_mention = (
        _looks_like_direct_mention(text_for_analysis, user_row)
        and conversation_type != "business"
        and (sender_is_known or conversation_type == "group")
    )
    # Heuristic: when voice transcript is empty but the sender is a known contact,
    # treat as a direct address (helps recover urgent voice notes when ASR failed).
    if not text_for_analysis and msg.get("media_type") == "voice" and sender_is_known:
        direct_mention = True
    allows_promotions = ub_history.get("allows_promotions") in ("1", 1, True, "true", "True")
    has_relationship = bool(ub_history)

    sender_trust_combined = {**biz_trust, **grp_sender_trust}
    group_state_for_scoring = dict(group_state)
    # Demote admin weight for non-urgent, announcement-style events (forms/open calls)
    if message_type == "event" and text_for_analysis and re.search(r"\b(form|open|add|sheet|no need to|join only if|form is open|open till|open until)\b", text_for_analysis, re.IGNORECASE):
        sender_trust_combined = dict(sender_trust_combined)
        sender_trust_combined.pop("is_admin", None)
        group_state_for_scoring.pop("is_admin", None)

    # If user does not allow promotions, treat promotional messages as spam
    if spam.get("promo_language", False) and not allows_promotions:
        spam["is_spam"] = True
    # If this is a business media message with no transcript and the user
    # historically reports or dismisses such messages, treat it as spam.
    if (
        not text_for_analysis
        and conversation_type == "business"
        and (engagement.get("report_rate", 0) > 0.1 or engagement.get("dismiss_rate", 0) > 0.6)
    ):
        spam["is_spam"] = True

    base = engine.base_action_score(
        message_type=message_type,
        sender_trust=sender_trust_combined,
        recipient_state=engagement,
        group_state=group_state_for_scoring,
        repetition=repetition,
        is_quiet_hours=quiet,
        is_saturated=daily_state["is_saturated"],
        has_business_relationship=has_relationship,
        allows_promotions=allows_promotions,
        direct_mention=direct_mention,
    )

    action = base["action"]
    confidence = base["confidence"]

    # --- Absolute safety override -------------------------------------------
    if is_scam:
        action = "mute"
        message_type = "scam"
        confidence = max(confidence, 0.85)
    elif spam["is_spam"] and message_type == "spam":
        action = "mute" if not (has_relationship and allows_promotions) else "digest"
        confidence = max(confidence, 0.78)

    # --- Muted group but urgent/direct-mention override ----------------------
    if group_state.get("is_group_muted") and message_type in ("urgent", "personal") and direct_mention and not is_scam:
        action = "notify"
        confidence = max(confidence, 0.8)

    # Demote announcement-style events (forms/open calls) to digest even if an admin posted
    if (
        message_type == "event"
        and text_for_analysis
        and re.search(r"\b(form|open|add|sheet|no need to|join only if|form is open|open till|open until)\b", text_for_analysis, re.IGNORECASE)
        and not is_scam
    ):
        action = "digest"
        confidence = max(confidence, 0.6)

    # Downgrade feedback/"we would love to hear" business messages to digest
    if (
        message_type == "business_update"
        and text_for_analysis
        and re.search(r"\b(feedback|we would love to hear|please click the link|rate your|give your valuable feedback)\b", text_for_analysis, re.IGNORECASE)
        and not is_scam
    ):
        action = "digest"
        confidence = max(confidence, 0.6)

    # If we decided to notify a personal/unknown message because it was a direct
    # address, mark it 'urgent' only when the content itself suggests urgency
    # (explicit urgent tokens) or when it is a voice note (short audio pings).
    if (
        action == "notify"
        and message_type in ("personal", "unknown")
        and direct_mention
        and not is_scam
        and (
            engine.URGENT_RE.search(text_for_analysis or "")
            or (msg.get("media_type") in ("voice",))
        )
    ):
        message_type = "urgent"

    # Special-case: muted business media messages with no transcript and explicit
    # opt-out/report history are considered 'spam' for labeling purposes.
    if (
        action == "mute"
        and message_type == "promotion"
        and conversation_type == "business"
        and not text_for_analysis
        and (not allows_promotions or engagement.get("report_rate", 0) > 0)
    ):
        message_type = "spam"

    # For business media (voice/image) where the user has explicitly opted out or
    # has a high dismiss/report history, label muted promotions as 'spam'. This
    # captures cases where promo language is conversational and not keyword-heavy.
    # Prefer an explicit opt-out record (ub_history) or a high report rate
    # before labeling promotions as 'spam' for business media. An empty
    # ub_history (no relationship) should not by itself make something spam.
    ub_opted_out = bool(ub_history) and str(ub_history.get("allows_promotions", "")).lower() in ("0", "false", "none")
    if (
        action == "mute"
        and message_type == "promotion"
        and conversation_type == "business"
        and msg.get("media_type") in ("voice", "image")
        and (ub_opted_out or engagement.get("report_rate", 0) > 0.1)
    ):
        message_type = "spam"

    reason = _build_reason(
        action=action,
        message_type=message_type,
        conversation_type=conversation_type,
        biz_trust=biz_trust,
        group_state=group_state,
        repetition=repetition,
        quiet=quiet,
        daily_state=daily_state,
        has_relationship=has_relationship,
        allows_promotions=allows_promotions,
        direct_mention=direct_mention,
        is_scam=is_scam,
        spam=spam,
        injection_attempt=injection_attempt,
        grp_sender_trust=grp_sender_trust,
    )

    evidence_str = ";".join(evidence_ids) if evidence_ids else "none"

    return {
        "action": action,
        "message_type": message_type,
        "reason": reason,
        "confidence": round(confidence, 2),
        "evidence_message_ids": evidence_str,
    }


def _build_reason(
    action,
    message_type,
    conversation_type,
    biz_trust,
    group_state,
    repetition,
    quiet,
    daily_state,
    has_relationship,
    allows_promotions,
    direct_mention,
    is_scam,
    spam,
    injection_attempt,
    grp_sender_trust,
) -> str:
    if injection_attempt and is_scam:
        return "The message tries to instruct the router, but the routing decision is based on the actual content and risk, which point to a scam."
    if is_scam:
        if biz_trust.get("domain_mismatch"):
            return "The sender's domain doesn't match the business's official domain and the message pushes for urgent payment or credential details."
        return "The message asks for urgent OTP, payment, or account verification through a suspicious flow."
    if message_type == "spam":
        if repetition.get("is_repeated"):
            return "The user has opted out of or repeatedly dismissed similar marketing messages."
        return "The message shows bulk-forward or generic promotional patterns typical of spam."
    if action == "notify" and grp_sender_trust.get("is_admin"):
        return "A trusted group admin sent a time-sensitive update that should interrupt the user."
    if action == "notify" and message_type == "urgent":
        return "The message contains a direct, time-sensitive request that should interrupt the user."
    if action == "notify" and message_type == "business_update" and has_relationship:
        return "A verified business is sending an update that matches the user's recent order or booking history."
    if action == "notify" and direct_mention:
        return "The sender directly addresses this user, so it warrants immediate attention."
    if action == "mute" and repetition.get("is_repeated"):
        return "Similar historical messages were ignored, dismissed, or muted by this user."
    if action == "mute" and group_state.get("is_group_muted"):
        return "The group is muted by the user and this message has no urgent, direct relevance."
    if action == "mute" and message_type == "promotion" and not allows_promotions:
        return "The user has opted out of or shown no interest in promotions from this sender."
    if action == "digest" and message_type == "promotion" and has_relationship and allows_promotions:
        return "The message matches the user's known interests but is still low priority."
    if action == "digest" and quiet:
        return "The message arrived during the user's quiet hours and is not urgent enough to interrupt now."
    if action == "digest" and daily_state.get("is_saturated"):
        return "The user has already received many notifications today, so this lower-priority message is batched."
    if action == "digest":
        return "The message is useful context but not urgent enough to interrupt the user right now."
    if action == "notify":
        return "Multiple signals (sender trust, content, and user context) agree this needs immediate attention."
    return "The message is low-value or repetitive for this user based on their history."
