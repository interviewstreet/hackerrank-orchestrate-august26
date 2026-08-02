"""Deterministic semantic classification and routing policy baseline.

The module has two distinct responsibilities:

* ``_message_type`` interprets the available text into a semantic category;
* ``route_message`` applies recipient/source context, policy and bounded history
  to choose the final notify/digest/mute action.

This separation prepares the architecture for a future LLM semantic assessor
without giving the model unrestricted authority over final routing.
"""

from __future__ import annotations

import re

from context_builder import build_message_context
from evidence_retriever import retrieve_evidence
from schemas import (
    DatasetBundle,
    DecisionTrace,
    EvidenceResult,
    MessageContext,
    MessageRecord,
    PredictionRow,
    RoutingResult,
)

# These regexes are the current lightweight semantic layer. They provide a
# deterministic comparison baseline and will eventually be supplemented or
# replaced by structured model assessment after multimodal normalization.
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


def _has_urgent_signal(text: str) -> bool:
    """Detect urgency while respecting explicit statements that negate it."""

    if any(phrase in text for phrase in ("nothing urgent", "not urgent", "no urgency")):
        return False
    return _matches_any(text, URGENT_PATTERNS)


def _message_type(message: MessageRecord, context: MessageContext) -> tuple[str, list[str]]:
    """Classify content only; do not decide the notification action here."""

    text = message.message_text.strip().lower()

    # Media without normalized content remains semantically unknown. Historical
    # source behaviour may later provide a cautious action fallback, but it
    # cannot reveal the actual message type.
    if not text and message.media_type:
        return "unknown", [f"{message.media_type} content has not yet been normalized"]

    # Safety-sensitive categories are checked before ordinary commercial or
    # transactional categories so an OTP theft attempt is not called payment.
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

    # Commercial intent takes precedence over generic forwarding: a forwarded
    # advertisement is still most usefully classified as a promotion.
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
        if not context.sender.known_sender and _matches_any(text, [r"found your number", r"volunteer sheet"]):
            return "unknown", ["comes from an unfamiliar personal sender with limited context"]
        return "personal", ["is an interpersonal message or direct request"]

    if _matches_any(text, PERSONAL_PATTERNS):
        return "personal", ["is an interpersonal message or direct request"]

    if message.conversation_type == "business":
        return "business_update", ["is a message from a business account without a clearer category"]

    return "unknown", ["does not clearly match a supported message category"]


def _apply_evidence(
    *,
    message: MessageRecord,
    message_type: str,
    action: str,
    reason: str,
    confidence: float,
    decisive_factors: list[str],
    policy_adjustments: list[str],
    evidence: EvidenceResult,
) -> tuple[str, str, float]:
    """Apply historical support without allowing history to become authority.

    Matching history normally adjusts confidence. It changes the action only for
    currently unknown media when strong same-source evidence exists. Clear scam,
    spam and urgency decisions are already made before this function and are not
    overridden by historical engagement.
    """

    dominant = evidence.dominant_action
    if evidence.conflicting:
        decisive_factors.append("CONFLICTING_HISTORY")
        confidence = max(0.0, confidence - 0.06)
        return action, reason, confidence

    if dominant is None:
        if not evidence.selected_message_ids:
            decisive_factors.append("NO_RELEVANT_HISTORY")
        return action, reason, confidence

    decisive_factors.append(f"HISTORY_{dominant.upper()}_SUPPORT")
    strongest = evidence.candidates[0] if evidence.candidates else None

    if dominant == action:
        if message_type != "unknown":
            confidence = min(0.98, confidence + 0.04)
        return action, reason, confidence

    if (
        message_type == "unknown"
        and message.media_type
        and strongest is not None
        and strongest.source_match >= 0.8
        and dominant in {"notify", "digest", "mute"}
    ):
        action = dominant
        confidence = max(confidence, min(0.68, 0.54 + strongest.relevance_score * 0.15))
        policy_adjustments.append("HISTORY_MEDIA_FALLBACK")
        reason = (
            "The media content is not yet normalized, but prior recipient behaviour "
            f"for the same source supports {dominant} handling."
        )
    else:
        # Disagreement between content policy and history lowers certainty but
        # does not automatically reverse the deterministic decision.
        confidence = max(0.0, confidence - 0.03)
    return action, reason, confidence


def route_message(bundle: DatasetBundle, message: MessageRecord) -> RoutingResult:
    """Run the complete deterministic route for one incoming message."""

    # Stage 1: collect factual context and recipient-scoped historical evidence.
    context = build_message_context(bundle, message)
    evidence = retrieve_evidence(bundle, message)

    # Stage 2: interpret the current content independently of routing policy.
    message_type, classification_factors = _message_type(message, context)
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
    decisive_factors: list[str] = []
    policy_adjustments: list[str] = []

    # Stage 3: deterministic policy. Safety and credible urgency are evaluated
    # before preferences and ordinary relevance so engagement cannot legitimize
    # a scam or suppress a genuine emergency.
    if risk:
        action = "mute"
        confidence = 0.94
        decisive_factors = ["SCAM_CREDENTIAL_REQUEST"]
        reason = "The message uses suspicious verification pressure and requests sensitive credentials or codes."
    elif message_type == "spam":
        action = "mute"
        confidence = 0.88
        decisive_factors = ["UNSOLICITED_BULK_CONTENT"]
        reason = "The content appears to be unsolicited bulk messaging with little recipient-specific value."
    elif message_type == "promotion":
        if context.business.promotion_opt_out:
            action = "mute"
            confidence = 0.91
            decisive_factors = ["PROMOTIONAL_CONTENT", "PROMOTION_OPT_OUT"]
            reason = "This is promotional content from a source whose promotions the user has opted out of."
        elif context.group.group_muted and message.conversation_type == "group":
            action = "mute"
            confidence = 0.82
            decisive_factors = ["PROMOTIONAL_CONTENT", "MUTED_GROUP"]
            reason = "This is a non-urgent promotion in a group the user has muted."
        elif context.business.allows_promotions or message.conversation_type == "group":
            action = "digest"
            confidence = 0.78
            decisive_factors = ["PROMOTIONAL_CONTENT", "NON_URGENT_CONTENT"]
            if context.business.allows_promotions:
                decisive_factors.append("PROMOTIONS_ALLOWED")
            reason = "This is a legitimate but non-urgent promotion that can be reviewed later."
        else:
            action = "mute"
            confidence = 0.72
            decisive_factors = ["PROMOTIONAL_CONTENT", "NO_ESTABLISHED_INTEREST"]
            reason = "This unsolicited promotion has no immediate value or established recipient interest."
    elif message_type in {"greeting", "forward"}:
        if context.group.group_muted or message.forwarded_count > 0:
            action = "mute"
            confidence = 0.80
            decisive_factors = ["LOW_PRIORITY_SOCIAL_CONTENT"]
            if context.group.group_muted:
                decisive_factors.append("MUTED_GROUP")
            if message.forwarded_count > 0:
                decisive_factors.append("FORWARDED_CONTENT")
            reason = "This low-priority forwarded or social content does not justify interrupting the user."
        else:
            action = "digest"
            confidence = 0.72
            decisive_factors = ["LOW_PRIORITY_SOCIAL_CONTENT", "SAFE_NON_URGENT"]
            reason = "This safe social message can be included in a later digest."
    elif message_type == "urgent" or time_critical_event:
        if context.recipient.inside_dnd and not direct_request and not time_critical_event:
            action = "digest"
            confidence = 0.66
            decisive_factors = ["UNCLEAR_URGENCY", "DND_ACTIVE"]
            reason = "The message may be useful, but its urgency is unclear during the user's quiet hours."
        else:
            action = "notify"
            confidence = 0.85
            decisive_factors = ["TIME_SENSITIVE_CONTENT"]
            if direct_request:
                decisive_factors.append("DIRECT_REQUEST")
            if time_critical_event:
                decisive_factors.append("TIME_CRITICAL_EVENT")
            reason = "The message contains a credible time-sensitive update or direct request requiring prompt attention."
    elif message_type == "business_update":
        trusted = context.business.verified and context.business.domain_match
        transactional_update = _matches_any(
            text,
            [r"\border\b", r"delivery", r"packed", r"shipped", r"booking", r"appointment", r"prescription"],
        )
        if trusted and context.business.active_relationship and transactional_update:
            action = "notify"
            confidence = 0.82
            decisive_factors = ["TRUSTED_BUSINESS", "ACTIVE_RELATIONSHIP", "TRANSACTIONAL_UPDATE"]
            reason = "A trusted business sent a relevant update connected to an existing transaction or service."
        elif trusted:
            action = "digest"
            confidence = 0.77
            decisive_factors = ["TRUSTED_BUSINESS", "NON_URGENT_CONTENT"]
            reason = "This appears to be a legitimate business update that does not require immediate attention."
        else:
            action = "digest"
            confidence = 0.62
            decisive_factors = ["BUSINESS_UPDATE", "LIMITED_SOURCE_CONTEXT"]
            reason = "The business update appears non-urgent, but the sender relationship is limited or unclear."
    elif message_type == "payment":
        if context.business.verified and context.business.domain_match:
            action = "digest"
            confidence = 0.78
            decisive_factors = ["PAYMENT_CONTENT", "TRUSTED_BUSINESS", "NON_URGENT_CONTENT"]
            reason = "This is a legitimate payment-related update that can be reviewed through the trusted service later."
        else:
            action = "digest"
            confidence = 0.60
            decisive_factors = ["PAYMENT_CONTENT", "LIMITED_SOURCE_CONTEXT"]
            reason = "This payment-related message is not clearly urgent and should be reviewed cautiously later."
    elif message_type == "event":
        action = "digest"
        confidence = 0.74
        decisive_factors = ["EVENT_CONTENT", "NON_URGENT_CONTENT"]
        reason = "This event or schedule information is useful but does not appear to require an immediate interruption."
    elif message_type == "personal":
        if direct_request and "nothing urgent" not in text and "no pressure" not in text:
            action = "notify"
            confidence = 0.76
            decisive_factors = ["PERSONAL_CONTENT", "DIRECT_REQUEST"]
            reason = "This is a direct personal request that is likely to need a timely response."
        else:
            action = "digest"
            confidence = 0.73
            decisive_factors = ["PERSONAL_CONTENT", "SAFE_NON_URGENT"]
            reason = "This personal message is safe and useful, but it does not require immediate attention."
    else:
        action = "digest"
        confidence = 0.55 if message.media_type else 0.60
        decisive_factors = ["INSUFFICIENT_CONTENT_EVIDENCE", "SAFE_FALLBACK"]
        reason = "The message appears safe, but there is not enough evidence to justify an immediate interruption."

    # Stage 4: explicit policy adjustment. Quiet hours can downgrade ordinary
    # notifications, but not credible urgency or time-critical events.
    if context.recipient.inside_dnd and action == "notify" and not (
        risk or urgent_language or time_critical_event
    ):
        action = "digest"
        confidence = min(confidence, 0.68)
        decisive_factors.append("DND_ACTIVE")
        policy_adjustments.append("DND_DOWNGRADE")
        reason = "The message is useful but not sufficiently urgent to interrupt the user during quiet hours."

    # Stage 5: apply bounded historical preference support after primary policy.
    action, reason, confidence = _apply_evidence(
        message=message,
        message_type=message_type,
        action=action,
        reason=reason,
        confidence=confidence,
        decisive_factors=decisive_factors,
        policy_adjustments=policy_adjustments,
        evidence=evidence,
    )

    # Stage 6: create one auditable source of truth, then derive the submission
    # row from it so the explanation and output cannot silently diverge.
    trace = DecisionTrace(
        message_id=message.message_id,
        context=context,
        message_type=message_type,
        classification_factors=tuple(classification_factors),
        action=action,
        decisive_factors=tuple(decisive_factors),
        reason=reason,
        confidence=max(0.0, min(1.0, confidence)),
        policy_adjustments=tuple(policy_adjustments),
        evidence_message_ids=evidence.selected_message_ids,
        evidence_candidates=evidence.candidates,
        evidence_support_scores=evidence.support_scores,
        evidence_dominant_action=evidence.dominant_action,
        evidence_conflicting=evidence.conflicting,
    )
    return RoutingResult(prediction=trace.to_prediction_row(), trace=trace)


def route_messages(bundle: DatasetBundle, messages: list[MessageRecord]) -> list[RoutingResult]:
    """Route a batch while preserving the input row order."""

    return [route_message(bundle, message) for message in messages]


def predict_message(bundle: DatasetBundle, message: MessageRecord) -> PredictionRow:
    """Compatibility wrapper for callers that only need the final prediction."""

    return route_message(bundle, message).prediction


def predict_messages(bundle: DatasetBundle, messages: list[MessageRecord]) -> list[PredictionRow]:
    """Compatibility wrapper used by the sample evaluator."""

    return [result.prediction for result in route_messages(bundle, messages)]
