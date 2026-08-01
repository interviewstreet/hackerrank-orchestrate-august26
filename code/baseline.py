from __future__ import annotations

import re
from datetime import time

from schemas import DatasetBundle, MessageRecord, PredictionRow

SCAM_PATTERNS = [
    r"\botp\b",
    r"\bpassword\b",
    r"\blogin code\b",
    r"\b6[ -]?digit code\b",
    r"verify now",
    r"account.*blocked",
    r"profile.*blocked",
    r"wallet verification failed",
    r"keep (?:your )?(?:account|access|payments).*active",
    r"reply with.*code",
]
PROMOTION_PATTERNS = [
    r"\bdiscount\b",
    r"\b\d+% off\b",
    r"\bsale\b",
    r"\boffer\b",
    r"\bcoupon\b",
    r"promo",
    r"use code",
    r"limited time",
    r"unsubscribe",
    r"reply stop",
    r"\bselling\b",
    r"for sale",
    r"pickup (?:is )?near",
    r"dm if interested",
    r"from rs[ .]?[0-9]",
]
GREETING_PATTERNS = [r"^good morning", r"^good evening", r"happy birthday", r"best wishes", r"blessings"]
FORWARD_PATTERNS = [r"\bfwd\b", r"forwarded", r"forward this", r"share with.*groups", r"as received"]
EVENT_PATTERNS = [
    r"appointment",
    r"\bmeeting\b",
    r"scheduled",
    r"schedule change",
    r"\btiming\b",
    r"consent",
    r"\bbus\b",
    r"\bevent\b",
    r"webinar",
    r"\bclass\b",
    r"\bschool\b",
    r"cultural night",
    r"leaving .* early",
    r"starts? at",
    r"join .* at",
]
PAYMENT_PATTERNS = [
    r"\bpayment\b",
    r"\bpay\b",
    r"\binvoice\b",
    r"\bfee\b",
    r"\brefund\b",
    r"\bcard payment\b",
    r"amount due",
    r"billing",
    r"transaction update",
]
BUSINESS_UPDATE_PATTERNS = [
    r"\border\b",
    r"delivery",
    r"shipped",
    r"packed",
    r"arriv",
    r"booking",
    r"account update",
    r"service update",
    r"claim",
    r"prescription",
    r"feedback",
    r"safety advisory",
]
URGENT_PATTERNS = [
    r"\burgent\b",
    r"\bemergency\b",
    r"right now",
    r"come online now",
    r"in \d+ minutes?",
    r"within \d+ minutes?",
    r"in \d+ hours?",
    r"before eod",
    r"today only",
    r"cannot wait",
    r"last-minute",
    r"quick help",
    r"alert threshold",
    r"escalation starts",
    r"fill drinking water now",
    r"missed morning supply",
]
PERSONAL_PATTERNS = [
    r"can you",
    r"could you",
    r"call me",
    r"call\?",
    r"are you",
    r"reached home",
    r"we can talk",
    r"just checking",
    r"when you get",
    r"nothing urgent",
    r"anyone watching",
    r"no pressure",
]
SPAM_PATTERNS = [r"bulk message", r"unsolicited marketing", r"daily deal alert"]


def _matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def _is_true(value: str | None) -> bool:
    return (value or "").strip() in {"1", "true", "True", "yes"}


def _int(value: str | None) -> int:
    try:
        return int((value or "0").strip() or 0)
    except ValueError:
        return 0


def _inside_dnd(message: MessageRecord, window: str | None) -> bool:
    if not window or "-" not in window:
        return False
    try:
        start_raw, end_raw = window.split("-", 1)
        start = time.fromisoformat(start_raw)
        end = time.fromisoformat(end_raw)
    except ValueError:
        return False
    current = message.created_at.time()
    if start <= end:
        return start <= current < end
    return current >= start or current < end


def _context(bundle: DatasetBundle, message: MessageRecord) -> dict[str, object]:
    user = bundle.users.get(message.user_id, {})
    membership = bundle.group_members.get((message.user_id, message.group_id or ""), {})
    group = bundle.groups.get(message.group_id or "", {})
    business = bundle.businesses.get(message.business_id or "", {})
    relationship = bundle.user_business_history.get((message.user_id, message.business_id or ""), {})

    summaries = bundle.daily_summaries.get(message.user_id, [])
    sent = sum(_int(row.get("notifications_sent")) for row in summaries)
    dismissed = sum(_int(row.get("notifications_dismissed")) for row in summaries)
    fatigue = dismissed / sent if sent else 0.0

    known_personal_sender = False
    if message.sender_user_id:
        known_personal_sender = any(
            record.message.user_id == message.user_id
            and record.message.sender_user_id == message.sender_user_id
            and record.message.created_at < message.created_at
            for record in bundle.historical_records
        )

    return {
        "user": user,
        "membership": membership,
        "group": group,
        "business": business,
        "relationship": relationship,
        "inside_dnd": _inside_dnd(message, user.get("do_not_disturb_window")),
        "notification_fatigue": fatigue,
        "group_muted": _is_true(membership.get("group_muted_by_user")),
        "group_role": membership.get("role", ""),
        "group_type": group.get("group_type", ""),
        "business_verified": _is_true(business.get("verified")),
        "domain_match": bool(business) and business.get("official_domain") == business.get("domain_used_by_sender"),
        "promotion_opt_out": bool((relationship.get("promotions_opted_out_at") or "").strip()),
        "allows_promotions": _is_true(relationship.get("allows_promotions")),
        "active_relationship": bool((relationship.get("why_user_knows_account") or "").strip()),
        "business_reports": _int(business.get("user_reports_30d")),
        "known_personal_sender": known_personal_sender,
    }


def _has_urgent_signal(text: str) -> bool:
    if any(phrase in text for phrase in ("nothing urgent", "not urgent", "no urgency")):
        return False
    return _matches_any(text, URGENT_PATTERNS)


def _message_type(message: MessageRecord, context: dict[str, object]) -> tuple[str, list[str]]:
    text = message.message_text.strip().lower()

    if not text and message.media_type:
        return "unknown", [f"{message.media_type} content has not yet been normalized"]

    scam_hits = sum(bool(re.search(pattern, text, re.IGNORECASE)) for pattern in SCAM_PATTERNS)
    credential_request = any(word in text for word in ("reply", "send", "enter", "confirm"))
    if scam_hits >= 2 or ("otp" in text and credential_request and "never ask" not in text):
        return "scam", ["requests sensitive credentials or verification through the message"]

    if _matches_any(text, SPAM_PATTERNS):
        return "spam", ["appears to be unsolicited bulk content"]

    if _matches_any(text, GREETING_PATTERNS):
        factors = ["primarily contains a greeting or social wish"]
        if _matches_any(text, FORWARD_PATTERNS) or message.forwarded_count > 0:
            factors.append("is forwarded or asks recipients to forward it")
        return "greeting", factors

    # Commercial intent remains a promotion even when it has been forwarded.
    if _matches_any(text, PROMOTION_PATTERNS):
        return "promotion", ["contains a sale, offer, advertisement, or marketplace listing"]

    if _matches_any(text, FORWARD_PATTERNS) or message.forwarded_count >= 3:
        return "forward", ["is forwarded informational content"]

    direct_urgent_request = _has_urgent_signal(text) and (
        "@" in text
        or message.conversation_type == "personal"
        or any(term in text for term in ("emergency", "alert threshold", "escalation starts", "water now"))
    )
    if direct_urgent_request:
        return "urgent", ["contains a direct and time-sensitive request"]

    if _matches_any(text, EVENT_PATTERNS):
        return "event", ["concerns a schedule, appointment, meeting, school notice, or event"]

    if _matches_any(text, BUSINESS_UPDATE_PATTERNS):
        return "business_update", ["provides an order, booking, service, or account update"]

    if _matches_any(text, PAYMENT_PATTERNS):
        return "payment", ["concerns a payment, fee, invoice, or transaction"]

    if message.conversation_type == "personal":
        if not context["known_personal_sender"] and _matches_any(text, [r"found your number", r"volunteer sheet"]):
            return "unknown", ["comes from an unfamiliar personal sender with limited context"]
        return "personal", ["is an interpersonal message or direct request"]

    if _matches_any(text, PERSONAL_PATTERNS):
        return "personal", ["is an interpersonal message or direct request"]

    if message.conversation_type == "business":
        return "business_update", ["is a message from a business account without a clearer category"]

    return "unknown", ["does not clearly match a supported message category"]


def predict_message(bundle: DatasetBundle, message: MessageRecord) -> PredictionRow:
    context = _context(bundle, message)
    message_type, _ = _message_type(message, context)
    text = message.message_text.lower()

    risk = message_type == "scam"
    urgent_language = _has_urgent_signal(text)
    direct_request = "@" in text or (
        message.conversation_type == "personal" and _matches_any(text, PERSONAL_PATTERNS)
    )
    time_critical_event = message_type == "event" and any(
        phrase in text
        for phrase in (
            "today",
            "now",
            "early",
            "15 mins",
            "scheduled time",
            "before",
            "timing and consent",
        )
    )

    if risk:
        action = "mute"
        confidence = 0.94
        reason = "The message uses suspicious verification pressure and requests sensitive credentials or codes."
    elif message_type == "spam":
        action = "mute"
        confidence = 0.88
        reason = "The content appears to be unsolicited bulk messaging with little recipient-specific value."
    elif message_type == "promotion":
        if context["promotion_opt_out"]:
            action = "mute"
            confidence = 0.91
            reason = "This is promotional content from a source whose promotions the user has opted out of."
        elif context["group_muted"] and message.conversation_type == "group":
            action = "mute"
            confidence = 0.82
            reason = "This is a non-urgent promotion in a group the user has muted."
        elif context["allows_promotions"] or message.conversation_type == "group":
            action = "digest"
            confidence = 0.78
            reason = "This is a legitimate but non-urgent promotion that can be reviewed later."
        else:
            action = "mute"
            confidence = 0.72
            reason = "This unsolicited promotion has no immediate value or established recipient interest."
    elif message_type in {"greeting", "forward"}:
        if context["group_muted"] or message.forwarded_count > 0:
            action = "mute"
            confidence = 0.80
            reason = "This low-priority forwarded or social content does not justify interrupting the user."
        else:
            action = "digest"
            confidence = 0.72
            reason = "This safe social message can be included in a later digest."
    elif message_type == "urgent" or time_critical_event:
        if context["inside_dnd"] and not direct_request and not time_critical_event:
            action = "digest"
            confidence = 0.66
            reason = "The message may be useful, but its urgency is unclear during the user's quiet hours."
        else:
            action = "notify"
            confidence = 0.85
            reason = "The message contains a credible time-sensitive update or direct request requiring prompt attention."
    elif message_type == "business_update":
        trusted = bool(context["business_verified"] and context["domain_match"])
        transactional_update = _matches_any(
            text,
            [r"\border\b", r"delivery", r"packed", r"shipped", r"booking", r"appointment", r"prescription"],
        )
        if trusted and context["active_relationship"] and transactional_update:
            action = "notify"
            confidence = 0.82
            reason = "A trusted business sent a relevant update connected to an existing transaction or service."
        elif trusted:
            action = "digest"
            confidence = 0.77
            reason = "This appears to be a legitimate business update that does not require immediate attention."
        else:
            action = "digest"
            confidence = 0.62
            reason = "The business update appears non-urgent, but the sender relationship is limited or unclear."
    elif message_type == "payment":
        if context["business_verified"] and context["domain_match"]:
            action = "digest"
            confidence = 0.78
            reason = "This is a legitimate payment-related update that can be reviewed through the trusted service later."
        else:
            action = "digest"
            confidence = 0.60
            reason = "This payment-related message is not clearly urgent and should be reviewed cautiously later."
    elif message_type == "event":
        action = "digest"
        confidence = 0.74
        reason = "This event or schedule information is useful but does not appear to require an immediate interruption."
    elif message_type == "personal":
        if direct_request and "nothing urgent" not in text and "no pressure" not in text:
            action = "notify"
            confidence = 0.76
            reason = "This is a direct personal request that is likely to need a timely response."
        else:
            action = "digest"
            confidence = 0.73
            reason = "This personal message is safe and useful, but it does not require immediate attention."
    else:
        action = "digest"
        confidence = 0.55 if message.media_type else 0.60
        reason = "The message appears safe, but there is not enough evidence to justify an immediate interruption."

    if context["inside_dnd"] and action == "notify" and not (risk or urgent_language or time_critical_event):
        action = "digest"
        confidence = min(confidence, 0.68)
        reason = "The message is useful but not sufficiently urgent to interrupt the user during quiet hours."

    return PredictionRow(
        message_id=message.message_id,
        action=action,
        message_type=message_type,
        reason=reason,
        confidence=max(0.0, min(1.0, confidence)),
        evidence_message_ids=(),
    )


def predict_messages(bundle: DatasetBundle, messages: list[MessageRecord]) -> list[PredictionRow]:
    return [predict_message(bundle, message) for message in messages]
