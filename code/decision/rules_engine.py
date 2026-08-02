"""Deterministic rule-based scoring: combines features into a message_type
guess and a base action + confidence. `policy.py` applies safety overrides
and tie-breaks on top of this module's output.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

PAYMENT_RE = re.compile(
    r"\b(invoice|bill (is |)due|payment (received|due|failed)|amount (due|payable)|"
    r"emi|autopay|pay(ment)? (of|for)|transaction (of|for)|paid successfully|"
    r"receipt attached)\b",
    re.IGNORECASE,
)
EVENT_RE = re.compile(
    r"\b(?:meeting|appointment|reminder|schedule[d]?|booking|reservation|"
    r"event|rsvp|tomorrow at|today at|starts at|slot confirmed|class (?:is )?"
    r"(?:today|tomorrow)|exam|deadline for submission|circular|consent (?:form|note)|"
    r"permission slip|leaving(?: \d+\s*(?:mins?|minutes|min))? early|schedule change|route change|time change|"
    r"early (?:today|departure)|(?:form (?:is )?open)|open (?:till|until))\b",
    re.IGNORECASE,
)
URGENT_RE = re.compile(
    r"\b(urgent|asap|emergency|immediately|right now|fill .* now|need .* now|please respond|"
    r"call me|help needed|can'?t reach|running late|stuck|heads[- ]up|"
    r"pulled to|last[- ]minute|before \d|in \d+ min|escalation|come online now|"
    r"reschedul\w*|cancelled|expire[sd]? (today|tonight|in)|will be blocked in)\b",
    re.IGNORECASE,
)
GREETING_RE = re.compile(
    r"\b(happy birthday|good morning|good night|congratulations|congrats|"
    r"happy (diwali|new year|holi|eid)|welcome to the (group|family)|best wishes)\b",
    re.IGNORECASE,
)
BUSINESS_UPDATE_RE = re.compile(
    r"\b(order (confirmed|shipped|delivered|out for delivery)|your (order|package)|"
    r"tracking (id|number)|has been dispatched|delivery (scheduled|update)|"
    r"appointment confirmed|booking confirmed|statement (is |)ready|feedback|rate your|we would love to hear|"
    r"safety advisory|safety notice|we never ask for otp|we never ask for your otp|please click the link to give|"
    r"customer service update|service advisory)\b",
    re.IGNORECASE,
)
PROMOTION_RE = re.compile(
    r"\b(sale|discount|% off|flat \d+%|\boffer\b|deal of the day|coupon|shop now|"
    r"buy now|limited time|new arrivals|exclusive for you|offer available)\b",
    re.IGNORECASE,
)
SELLING_RE = re.compile(
    r"\b(selling|for sale|barely used|slightly used|no crash damage|"
    r"photos for the .* are attached|pickup (is |)near|bought last year)\b",
    re.IGNORECASE,
)
NEGATED_URGENCY_RE = re.compile(
    r"\b(nothing urgent|not urgent|no rush|no hurry|don'?t worry|all good|"
    r"no need to (call|reply|respond))\b",
    re.IGNORECASE,
)
FORWARD_HINT_RE = re.compile(
    r"\b(forwarded|fwd\b|fwd:|fwd as|please forward|share (this|with))\b",
    re.IGNORECASE,
)


def classify_message_type(
    text: str,
    conversation_type: str,
    is_scam: bool,
    is_spam: bool,
    forwarded_count: int,
) -> str:
    if is_scam:
        return "scam"
    if is_spam:
        return "spam"

    text = text or ""

    if FORWARD_HINT_RE.search(text) and forwarded_count >= 2:
        return "forward"
    if PAYMENT_RE.search(text):
        return "payment"
    if PROMOTION_RE.search(text) or SELLING_RE.search(text):
        return "promotion"
    if URGENT_RE.search(text) and not NEGATED_URGENCY_RE.search(text):
        return "urgent"
    if EVENT_RE.search(text):
        return "event"
    if GREETING_RE.search(text):
        return "greeting"
    if conversation_type == "business" and BUSINESS_UPDATE_RE.search(text):
        return "business_update"
    if conversation_type == "business" and text.strip():
        return "promotion"
    if text.strip():
        return "personal"
    return "unknown"


def base_action_score(
    message_type: str,
    sender_trust: dict,
    recipient_state: dict,
    group_state: dict,
    repetition: dict,
    is_quiet_hours: bool,
    is_saturated: bool,
    has_business_relationship: bool,
    allows_promotions: bool,
    direct_mention: bool,
) -> dict:
    """Return {"action": ..., "confidence": ..., "signals_agree": int} using
    additive scoring: positive score -> notify, mid -> digest, negative ->
    mute. Confidence reflects how many signals point the same way.
    """
    score = 0.0
    agree = 0

    # message-type baseline
    type_weight = {
        "urgent": 2.5,
        "payment": 1.5,
        "event": 1.5,
        "business_update": 1.0,
        "personal": 0.2,
        "greeting": -0.5,
        "promotion": -0.5,
        "forward": -1.5,
        "unknown": -0.3,
    }
    score += type_weight.get(message_type, 0.0)

    # demote business updates that don't match a user's recent relationship
    if message_type == "business_update" and not has_business_relationship:
        score -= 0.8
        agree += 1

    # repetition dampens
    if repetition.get("is_repeated") and message_type in ("promotion", "greeting", "forward", "spam", "personal", "unknown"):
        score -= 1.5
        agree += 1

    # recipient historical dismiss/report behavior
    if recipient_state.get("dismiss_rate", 0) > 0.6:
        score -= 1.0
        agree += 1
    if recipient_state.get("report_rate", 0) > 0.1:
        score -= 1.5
        agree += 1

    # quiet hours / saturation raise the bar for notify
    if is_quiet_hours:
        score -= 1.2
    if is_saturated:
        score -= 0.8

    # group muted lowers unless direct mention
    if group_state.get("is_group_muted") and not direct_mention:
        score -= 1.5
        agree += 1
    if direct_mention:
        score += 1.0
        agree += 1

    # business relationship / opt-in raises promo-type value
    if message_type == "promotion":
        if has_business_relationship and allows_promotions:
            score += 0.8
            agree += 1
        elif has_business_relationship and not allows_promotions:
            score -= 1.0
            agree += 1

    # verified/trusted sender + admin role raises confidence in either direction
    if sender_trust.get("verified"):
        score += 0.5
        agree += 1
    # admin role gives a modest extra weight (don't force notify for non-urgent admin posts)
    if sender_trust.get("is_admin") or group_state.get("is_admin"):
        score += 0.3
        agree += 1

    if score >= 1.2:
        action = "notify"
    elif score <= -1.2:
        action = "mute"
    else:
        action = "digest"

    confidence = min(
        config.CONFIDENCE_MAX,
        max(config.CONFIDENCE_MIN, config.BASE_CONFIDENCE + 0.03 * agree - 0.02 * max(0, 3 - agree)),
    )
    return {"action": action, "confidence": round(confidence, 2), "score": score, "signals_agree": agree}
