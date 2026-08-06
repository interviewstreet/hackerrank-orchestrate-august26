from __future__ import annotations

from notification_router.evidence import EvidenceSelection


def base_reason(rule_id: str, has_content: bool) -> str:
    templates = {
        "safety_gate": (
            "The message contains high-risk wording or requests sensitive action."
        ),
        "preference_digest": (
            "The promotion is relevant enough to keep but does not require interruption."
        ),
        "preference_mute": (
            "The promotion conflicts with the user's preferences or interaction pattern."
        ),
        "quiet_hours_digest": (
            "The message is relevant but deferred because it arrived during quiet hours."
        ),
        "urgency_notify": (
            "The content is time-sensitive and relevant to the user."
            if has_content
            else "Trusted context indicates urgency although the media could not be interpreted."
        ),
        "default_digest": (
            "The message is useful but not urgent enough to interrupt."
            if has_content
            else "The message is deferred because its media could not be interpreted fully."
        ),
        "default_mute": (
            "The message has low value for the user."
            if has_content
            else "Unavailable media and source context indicate low value or risk."
        ),
        "ambiguity_digest": (
            "The message may be relevant, but its immediate intent is unclear."
        ),
        "ambiguity_safety_mute": (
            "The message is ambiguous and contains independent suspicious signals."
        ),
    }
    return templates[rule_id]


def render_reason(
    rule_id: str,
    has_content: bool,
    evidence: EvidenceSelection,
) -> str:
    reason = base_reason(rule_id, has_content)
    if not evidence.message_ids:
        return reason

    subject = (
        f"{'Recent' if evidence.recent else 'Similar'} messages"
        f"{' from this sender' if evidence.same_sender else ' from this source'}"
    )
    evidence_templates = {
        ("safety_gate", "reported"): (
            f" {subject} were reported."
        ),
        ("safety_gate", "negative"): (
            f" {subject} were dismissed or muted."
        ),
        ("preference_mute", "negative"): (
            f" {subject} were dismissed, muted, or reported."
        ),
        ("default_mute", "negative"): (
            f" {subject} were dismissed, muted, or reported."
        ),
        ("preference_digest", "positive"): (
            f" {subject} received positive engagement."
        ),
        ("urgency_notify", "positive"): (
            f" {subject} received positive engagement."
        ),
        ("default_digest", "positive"): (
            f" {subject} received positive engagement."
        ),
        ("ambiguity_digest", "positive"): (
            f" {subject} received positive engagement."
        ),
        ("ambiguity_safety_mute", "reported"): (
            f" {subject} were reported."
        ),
        ("ambiguity_safety_mute", "negative"): (
            f" {subject} were dismissed, muted, or reported."
        ),
    }
    return f"{reason}{evidence_templates.get((rule_id, evidence.support_kind), '')}"
