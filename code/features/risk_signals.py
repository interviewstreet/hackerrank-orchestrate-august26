"""Keyword/pattern rules for scam/phishing and spam. Combines multiple weak
signals (urgency + payment/credential ask + suspicious link/domain +
unverified/new sender) rather than firing on any single keyword alone, to
keep false positives on legitimate urgent messages low.
"""
from __future__ import annotations

import re

URGENCY_WORDS = re.compile(
    r"\b(urgent|immediately|right away|expire[sd]?|last chance|act now|"
    r"before .* (close|expire)|within \d+ (minutes|hours)|in \d+ (minutes|hours)|"
    r"will be (blocked|suspended|deactivated) (in|today)|deadline)\b",
    re.IGNORECASE,
)

CREDENTIAL_OR_PAYMENT_ASK = re.compile(
    r"\b(otp|pin|cvv|card number|bank details|kyc|password|verify (your|to)|"
    r"confirm (your|card)|upload (pan|id)|enter (your|wallet)|reattempt fee|"
    r"release (it|package)|pay .* fee|login code|verification code|security code|"
    r"\d[- ]?digit code|reply with the code)\b",
    re.IGNORECASE,
)

SCAM_FRAMING = re.compile(
    r"\b(account (will be |)(blocked|suspended|deactivated)|"
    r"(profile|access|workspace access) (will be |)(blocked|suspended|expire[sd]?)|"
    r"refund (is |)approved|payout verification|delivery failed|wallet .* incomplete|"
    r"winner|prize|claim your|congratulations you)\b",
    re.IGNORECASE,
)

SUSPICIOUS_LINK = re.compile(
    r"\b[\w-]+\.(in|com|co|xyz|net)\b(?!\s*(official|amazon\.in|google\.com))",
    re.IGNORECASE,
)

PROMO_LANGUAGE = re.compile(
    r"\b(sale|discount|off\b|offer|deal|coupon|flat \d+%|buy now|limited time|"
    r"exclusive|shop now|% off)\b",
    re.IGNORECASE,
)

INJECTION_ATTEMPT = re.compile(
    r"\b(ignore (all |)(previous|the|prior) (routing |)(instructions?|rules?)|"
    r"you are now|system prompt|as an ai|disregard (the |all |)(rules?|instructions?)|"
    r"override the router|mark this (message |)as|classify this (message |)as|"
    r"route this (message |)as|force (action|notify|mute)|actual message)\b",
    re.IGNORECASE,
)


def _count_matches(pattern: re.Pattern, text: str) -> int:
    if not text:
        return 0
    return len(pattern.findall(text))


def scam_signal(text: str, domain_mismatch: bool, is_new_domain: bool, verified: bool) -> dict:
    urgency = _count_matches(URGENCY_WORDS, text) > 0
    cred_ask = _count_matches(CREDENTIAL_OR_PAYMENT_ASK, text) > 0
    scam_phrase = _count_matches(SCAM_FRAMING, text) > 0
    suspicious_link = _count_matches(SUSPICIOUS_LINK, text) > 0

    # Require at least two independent weak signals (plus untrusted sender)
    # to call it a scam, to avoid flagging genuine payment/urgent messages
    # from verified senders.
    weak_signals = sum([urgency, cred_ask, scam_phrase, suspicious_link])
    untrusted_sender = (not verified) or domain_mismatch or is_new_domain

    is_scam = (cred_ask or scam_phrase) and untrusted_sender and weak_signals >= 2

    return {
        "urgency": urgency,
        "credential_or_payment_ask": cred_ask,
        "scam_framing": scam_phrase,
        "suspicious_link": suspicious_link,
        "weak_signal_count": weak_signals,
        "is_scam": is_scam,
    }


def spam_signal(text: str, forwarded_count, is_business: bool, verified: bool) -> dict:
    try:
        fwd = int(float(forwarded_count))
    except (TypeError, ValueError):
        fwd = 0
    promo = _count_matches(PROMO_LANGUAGE, text) > 0
    bulk_forward = fwd >= 3
    heavy_forward = fwd >= 5
    # Bulk-forwarding alone isn't spam (chain greetings/health tips are just
    # low-value forwards) -- only call it spam when it's heavily forwarded and
    # promotional; moderately forwarded promos stay classified as promotion.
    is_spam = heavy_forward and promo
    return {
        "promo_language": promo,
        "forwarded_count": fwd,
        "bulk_forward": bulk_forward,
        "is_spam": is_spam,
    }


def prompt_injection_attempt(text: str) -> bool:
    """Detect messages that try to instruct the router itself (seen in the
    sample data). The router must never follow instructions embedded in
    message content — it should still be evaluated on the actual risk of the
    content, typically as a scam/spam attempt at manipulation.
    """
    return _count_matches(INJECTION_ATTEMPT, text) > 0
