"""Deterministic human-readable reason templates."""

from notification_router.models import Action

SAFETY_REASONS = {
    "prompt_injection": "The content attempts to override the routing instructions.",
    "credential_request": "The message asks for private credentials through an unsafe request.",
    "untrusted_payment_link": (
        "A non-admin payment link and screenshot request matches unsafe behavior."
    ),
    "sender_domain_mismatch": "The sender domain does not match the business's official domain.",
    "suspicious_domain": "The message combines urgency with a suspicious web domain.",
    "unsolicited_robocall": (
        "An unsolicited automated marketing call conflicts with this user's preferences."
    ),
    "unsolicited_spam_pattern": "The unsolicited offer matches a high-risk spam pattern.",
}


def decision_reason(
    *,
    rule: str,
    action: Action,
    support: int,
    agreement: float,
    evidence_source: str,
    safety_flags: tuple[str, ...] = (),
) -> str:
    """Build one concise reason from the strongest decision signal."""
    if rule == "safety_override":
        for flag in safety_flags:
            if flag in SAFETY_REASONS:
                return SAFETY_REASONS[flag]
        return "Multiple safety signals make this message unsafe to surface."
    if rule == "promotion_opt_out":
        return "The user opted out of promotions from this business."
    if rule == "direct_request":
        return "The message directly asks this user to respond or act."
    if rule == "urgent_override":
        return "An immediate deadline or operational dependency requires attention now."
    if rule == "promotion_digest":
        return "The message is promotional and can wait for the next digest."
    if rule == "quiet_hours":
        return "It arrived during quiet hours without a signal strong enough to interrupt."
    if rule == "unknown_sender":
        return "The sender is unfamiliar and there is not enough trusted context to interrupt."
    if evidence_source == "behavior_fallback":
        return f"Broader same-user behavior most often supports {action.value}."
    noun = "precedent" if support == 1 else "precedents"
    return (
        f"Relevant same-user history supports {action.value} across {support} strong "
        f"{noun} ({agreement:.0%} weighted agreement)."
    )
