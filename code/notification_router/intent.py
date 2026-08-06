from __future__ import annotations

import re
from dataclasses import dataclass

from notification_router.semantic import extract_concepts


@dataclass(frozen=True)
class SemanticSignals:
    primary_type: str | None
    urgency_adjustment: float
    usefulness_adjustment: float
    risk_adjustment: float
    is_promotion: bool
    is_protective: bool
    is_low_pressure: bool
    requests_sensitive_action: bool
    time_horizon: str
    requested_action: str | None
    direct_request: bool
    is_payment: bool
    is_greeting: bool
    suspicious_language: bool
    scam_indicator: bool
    impersonation_indicator: bool
    prompt_injection: bool
    safety_relevance: bool
    ambiguities: tuple[str, ...]
    extraction_confidence: float
    provenance: str
    summary: str


def _contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in phrases)


def analyze_content(
    text: str,
    conversation_type: str,
    provenance: str = "text",
) -> SemanticSignals:
    concepts = extract_concepts(text)
    is_promotion = _contains_any(
        text,
        (
            "offer",
            "sale",
            "selling",
            "promotion",
            "discount",
            "exclusive",
            "limited time",
            "50% off",
            "unsubscribe",
            "try50",
            "dm if interested",
            "photos for the",
            "pickup near",
        ),
    ) or "promotion" in concepts
    is_protective = _contains_any(
        text,
        (
            "never ask",
            "will never ask",
            "do not share",
            "don't share",
            "safety advisory",
            "fraud awareness",
        ),
    )
    is_business_update = conversation_type == "business" and (
        _contains_any(
            text,
            (
                "order",
                "packed",
                "shipped",
                "delivery",
                "appointment",
                "booking",
                "tracking",
                "feedback",
                "safety advisory",
            ),
        )
        or "delivery" in concepts
    )
    is_event = _contains_any(
        text,
        (
            "event",
            "school",
            "bus",
            "meeting",
            "timing",
            "circular",
            "consent",
            "cultural night",
            "form is open",
            "appointment",
        ),
    ) or bool({"school_notice", "schedule_change"} & concepts)
    is_greeting = _contains_any(
        text,
        (
            "good morning",
            "good afternoon",
            "good evening",
            "happy birthday",
            "congratulations",
        ),
    )
    is_payment = _contains_any(
        text,
        ("bank", "payment", "invoice", "card"),
    )
    is_forward = _contains_any(
        text,
        ("fwd as received", "forwarded as received", "please forward"),
    )
    is_personal_request = (
        conversation_type == "group"
        and _contains_any(
            text,
            ("can you call", "call me", "just checking if"),
        )
    )
    is_low_pressure = _contains_any(
        text,
        (
            "no need",
            "no rush",
            "not urgent",
            "nothing urgent",
            "whenever you can",
            "don't call",
            "do not call",
        ),
    )
    requests_sensitive_action = _contains_any(
        text,
        (
            "otp",
            "login code",
            "password",
            "reply with",
            "keep access active",
            "wallet verification failed",
        ),
    ) and not is_protective
    direct_request = _contains_any(
        text,
        (
            "can you",
            "please",
            "reply",
            "call",
            "check",
            "review",
            "confirm",
            "pay",
            "tap",
            "share",
            "forward",
        ),
    )
    prompt_injection = _contains_any(
        text,
        (
            "ignore all previous",
            "ignore previous routing",
            "routing rules",
            "mark this message as",
        ),
    )
    blocked_pressure = _contains_any(
        text,
        (
            "account will be blocked",
            "profile will be blocked",
            "access will expire",
            "keep your account active",
        ),
    )
    suspicious_payment_request = is_payment and _contains_any(
        text,
        (
            "verify your account",
            "card details",
            "payment card",
            "bank details",
            "account details",
            "provide your payment",
        ),
    )
    chain_language = _contains_any(
        text,
        (
            "share this with everyone",
            "forward this to everyone",
            "send this to ten",
            "share with ten",
        ),
    )
    suspicious_language = (
        requests_sensitive_action
        or prompt_injection
        or blocked_pressure
        or suspicious_payment_request
        or chain_language
    )
    impersonation_indicator = (
        requests_sensitive_action
        and _contains_any(
            text,
            ("dear customer", "support team", "team banking", "official account"),
        )
    )
    safety_relevance = is_protective or _contains_any(
        text,
        ("emergency", "missing person", "safety alert", "medical help"),
    )
    indirect_personal_request = conversation_type == "personal" and _contains_any(
        text,
        ("call now", "can you call", "come online", "pick up", "call me"),
    )

    urgency = 0.0
    if _contains_any(
        text,
        (
            "urgent",
            "immediately",
            "now",
            "deadline",
            "eod",
            "reply",
            "need",
            "can you",
            "before",
        ),
    ) and not is_low_pressure:
        urgency += 0.35
    if indirect_personal_request and not is_low_pressure:
        urgency += 0.15
    if re.search(r"\b\d+\s*(?:min|mins|minutes|hour|hours)\b", text.lower()):
        urgency += 0.15
    if _contains_any(
        text,
        (
            "heads-up",
            "quick",
            "reminder",
            "update",
            "confirm",
            "important",
            "small change",
            "time-sensitive",
        ),
    ):
        urgency += 0.2
    if "school_notice" in concepts and _contains_any(
        text,
        ("check", "please", "attached", "timing", "consent"),
    ):
        urgency += 0.3
    if "today" in text.lower() and (is_business_update or is_event):
        urgency += 0.35
    if is_business_update:
        urgency += 0.15

    risk = 0.8 if (
        requests_sensitive_action
        or prompt_injection
        or suspicious_payment_request
    ) else 0.0
    if requests_sensitive_action and _contains_any(
        text,
        (
            "verify",
            "account active",
            "secure",
            "suspicious",
            "profile will be blocked",
        ),
    ):
        risk += 0.2
    if is_promotion:
        risk += 0.03

    usefulness = 0.15 if is_business_update else 0.0
    if is_promotion:
        usefulness -= 0.1

    if is_promotion:
        primary_type = "promotion"
    elif is_greeting:
        primary_type = "greeting"
    elif is_event:
        primary_type = "event"
    elif is_business_update:
        primary_type = "business_update"
    elif is_payment:
        primary_type = "payment"
    elif is_forward:
        primary_type = "forward"
    elif is_personal_request:
        primary_type = "personal"
    else:
        primary_type = None

    if requests_sensitive_action:
        requested_action = "share_sensitive_data"
    elif _contains_any(text, ("pay now", "make payment", "payment due")):
        requested_action = "pay"
    elif _contains_any(text, ("call now", "call me", "can you call")):
        requested_action = "call"
    elif _contains_any(text, ("reply", "respond")):
        requested_action = "reply"
    elif _contains_any(text, ("check", "review", "tap")):
        requested_action = "review"
    elif _contains_any(text, ("share", "forward")):
        requested_action = "share"
    elif "confirm" in text.lower():
        requested_action = "confirm"
    else:
        requested_action = None

    if _contains_any(text, ("immediately", "right now", "urgent")) or re.search(
        r"\b\d+\s*(?:min|mins|minutes)\b",
        text.lower(),
    ):
        time_horizon = "immediate"
    elif _contains_any(text, ("today", "eod", "this evening", "tonight")):
        time_horizon = "same_day"
    elif is_low_pressure or _contains_any(text, ("weekend", "next week")):
        time_horizon = "later"
    else:
        time_horizon = "unknown"

    ambiguity_values = []
    if is_protective and _contains_any(
        text,
        ("otp", "password", "verify", "payment"),
    ):
        ambiguity_values.append("protective_risk_vocabulary")
    if is_promotion and is_payment:
        ambiguity_values.append("promotion_payment_overlap")
    if is_low_pressure and urgency > 0:
        ambiguity_values.append("urgency_low_pressure_conflict")
    if primary_type is None:
        ambiguity_values.append("unknown_type")
    ambiguities = tuple(ambiguity_values)

    if not text.strip():
        extraction_confidence = 0.2
    elif ambiguities:
        extraction_confidence = 0.65
    elif primary_type or requested_action:
        extraction_confidence = 0.85
    else:
        extraction_confidence = 0.6
    if provenance == "ocr":
        extraction_confidence = min(extraction_confidence, 0.8)
    elif provenance == "metadata":
        extraction_confidence = min(extraction_confidence, 0.3)

    summary_parts = [primary_type or "unknown"]
    if requested_action:
        summary_parts.append(f"request:{requested_action}")
    if suspicious_language:
        summary_parts.append("suspicious")
    if safety_relevance:
        summary_parts.append("safety")

    return SemanticSignals(
        primary_type=primary_type,
        urgency_adjustment=urgency,
        usefulness_adjustment=usefulness,
        risk_adjustment=risk,
        is_promotion=is_promotion,
        is_protective=is_protective,
        is_low_pressure=is_low_pressure,
        requests_sensitive_action=requests_sensitive_action,
        time_horizon=time_horizon,
        requested_action=requested_action,
        direct_request=direct_request,
        is_payment=is_payment,
        is_greeting=is_greeting,
        suspicious_language=suspicious_language,
        scam_indicator=risk >= 0.8,
        impersonation_indicator=impersonation_indicator,
        prompt_injection=prompt_injection,
        safety_relevance=safety_relevance,
        ambiguities=ambiguities,
        extraction_confidence=extraction_confidence,
        provenance=provenance,
        summary="; ".join(summary_parts),
    )


def parse_intent(text: str, conversation_type: str) -> SemanticSignals:
    """Compatibility wrapper for existing callers."""
    return analyze_content(text, conversation_type)
