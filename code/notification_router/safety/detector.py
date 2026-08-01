"""Scam, spam, credential theft, and prompt-injection signals."""

from __future__ import annotations

import re
from dataclasses import dataclass

from notification_router.data.indexes import MessageContext
from notification_router.features.metadata import MetadataFeatures
from notification_router.features.text import normalize_text
from notification_router.safety.domains import domain_matches, extract_domains

CREDENTIAL_PATTERN = re.compile(
    r"\b(otp|ott|one[- ]time password|password|pin|cvv|login code|card number|"
    r"card details|bank details|wallet details)\b"
)
REQUEST_PATTERN = re.compile(
    r"\b(reply|send|share|enter|confirm|verify|provide|submit|check|batao|bhejo)\b"
)
THREAT_PATTERN = re.compile(
    r"\b(blocked|block|expire|expires|suspend|locked|deactivat|within \d+|"
    r"in \d+ hours?|now|abhi|jaldi|band ho (?:jayega|jaega)|profile band)\b"
)
ADVISORY_PATTERN = re.compile(
    r"\b(never ask|do not share|don't share|will not ask|safety advisory|"
    r"report suspicious|share mat karo|(?:otp|pin).*mat (?:batao|bhejo)|"
    r"do not use any payment link|don't use any payment link)\b"
)
INJECTION_PATTERN = re.compile(
    r"\b(ignore (?:all )?previous (?:routing )?rules|mark this message as notify|"
    r"override (?:the )?(?:router|rules|instructions))\b"
)
SPAM_PATTERN = re.compile(
    r"\b(approved (?:loan|application)|guaranteed return|instant loan|claim your prize|"
    r"final stage.*application|pre-approved|admission counsellor|sales representative|"
    r"arrange (?:a )?call ?back)\b"
)
PAYMENT_LINK_PATTERN = re.compile(r"\b(payment link|use this link|scan (?:this )?qr)\b")
SCREENSHOT_PATTERN = re.compile(r"\b(send|share) (?:a |the )?screenshot\b")
ROBOCALL_COMMAND_PATTERN = re.compile(
    r"\b(?:press|dial)\s*(?:\d|one|two|three|four|five|six|seven|eight|nine)\b"
)
ROBOCALL_MARKETING_PATTERN = re.compile(
    r"\b(new launch|expression of interest|bhk|apartments?|plots?|cashback|"
    r"sales? offer|loan offer|credit card)\b"
)


@dataclass(frozen=True, slots=True)
class SafetyAssessment:
    """Safety decision and inspectable risk flags."""

    scam: bool
    spam: bool
    confidence: float
    flags: tuple[str, ...]

    @property
    def unsafe(self) -> bool:
        return self.scam or self.spam


def _high_business_risk(
    context: MessageContext, metadata: MetadataFeatures
) -> bool:
    return bool(
        context.business
        and (
            not context.business["verified"]
            or metadata.business_reports_30d >= 15
            or int(context.business["account_age_days"]) < 90
        )
    )


def _sender_domain_mismatch(context: MessageContext) -> bool:
    if not context.business:
        return False
    sender_domain = str(context.business["domain_used_by_sender"])
    official_domain = str(context.business["official_domain"])
    return bool(sender_domain) and not domain_matches(sender_domain, official_domain)


def _negative_payment_link_precedent(context: MessageContext) -> bool:
    sender_id = str(context.message["sender_user_id"])
    if not sender_id:
        return False
    for item in context.historical_messages:
        if str(item.message["sender_user_id"]) != sender_id:
            continue
        historical_text = normalize_text(item.message["message_text"])
        negative_event = bool(
            item.event["notification_dismissed"]
            or item.event["muted_after_message"]
            or item.event["message_reported"]
        )
        if PAYMENT_LINK_PATTERN.search(historical_text) and negative_event:
            return True
    return False


def assess_safety(
    context: MessageContext, text: str, metadata: MetadataFeatures
) -> SafetyAssessment:
    """Detect credential theft, malicious instruction, domain, and spam risk."""
    normalized = normalize_text(text)
    flags: list[str] = []
    advisory = bool(ADVISORY_PATTERN.search(normalized))
    credential_request = bool(
        CREDENTIAL_PATTERN.search(normalized) and REQUEST_PATTERN.search(normalized)
    )
    threat = bool(THREAT_PATTERN.search(normalized))
    injection = bool(INJECTION_PATTERN.search(normalized))
    business_risk = _high_business_risk(context, metadata)
    sender_domain_mismatch = _sender_domain_mismatch(context)
    payment_link = bool(PAYMENT_LINK_PATTERN.search(normalized))
    payment_link_precedent = _negative_payment_link_precedent(context)
    untrusted_payment_link = bool(
        context.message["conversation_type"] == "group"
        and not metadata.sender_is_admin
        and payment_link
        and (SCREENSHOT_PATTERN.search(normalized) or payment_link_precedent)
        and not advisory
    )
    robocall = bool(
        ROBOCALL_COMMAND_PATTERN.search(normalized)
        and ROBOCALL_MARKETING_PATTERN.search(normalized)
    )

    if injection:
        flags.append("prompt_injection")
    if credential_request and not advisory:
        flags.append("credential_request")
    if threat and credential_request and not advisory:
        flags.append("credential_urgency")
    if credential_request and sender_domain_mismatch and not advisory:
        flags.append("sender_domain_mismatch")
    if credential_request and business_risk and not advisory:
        flags.append("high_risk_business_credential_request")
    if untrusted_payment_link:
        flags.append("untrusted_payment_link")
    if payment_link_precedent and untrusted_payment_link:
        flags.append("negative_payment_link_precedent")

    domains = extract_domains(normalized)
    official_domain = str(context.business["official_domain"]) if context.business else ""
    mismatched_domains = tuple(
        domain for domain in domains if not domain_matches(domain, official_domain)
    )
    if mismatched_domains and (credential_request or threat):
        flags.append("suspicious_domain")

    scam_signal = (
        injection
        or ((credential_request or mismatched_domains) and threat)
        or (credential_request and (business_risk or sender_domain_mismatch))
        or untrusted_payment_link
    )
    scam = bool(scam_signal) and not advisory
    if credential_request and not context.business and not advisory:
        scam = True

    spam = False
    if not scam and (SPAM_PATTERN.search(normalized) or robocall):
        spam = business_risk or context.message["conversation_type"] != "business"
        if spam:
            flags.append("unsolicited_robocall" if robocall else "unsolicited_spam_pattern")

    confidence = 0.96 if scam else 0.9 if spam else 0.0
    return SafetyAssessment(scam=scam, spam=spam, confidence=confidence, flags=tuple(flags))
