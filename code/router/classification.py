"""Deterministic, provider-neutral message classification signals.

This module derives small, transparent, independently testable signals from
an already-assembled `router.context.AssembledContext` plus the incoming
message's own text: a coarse domain/topic tag, separate risk/trust/
relevance/urgency scores, and an `action_required` intent flag.

It never decides a final routing action or output `message_type` -- that
decision (and any personalized policy override) lives in `router.policy`.
It never performs OCR/ASR/media-content inference: an optional
`media_type`/`media_id` pair is accepted purely to record that a media
reference exists (so a later stage can state that content evaluation is
deferred), never to guess at what that media contains.

Deterministic and stdlib-only: no wall-clock time, randomness, network,
ML/LLM, or third-party provider SDK is used anywhere in this module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from router.context import AssembledContext

# ---------------------------------------------------------------------------
# Coarse topic keyword tables (documented, deterministic substring/regex
# matching over lower-cased message text only -- never historical message
# text, which is never available beyond ids/booleans in AssembledContext).
# ---------------------------------------------------------------------------

# Classic scam/phishing pressure-tactic phrases. Deliberately narrow and
# literal (not a generic "risk" wordlist) so matches are easy to audit.
_SCAM_KEYWORDS: tuple[str, ...] = (
    "scan this qr",
    "clearance amount",
    "account will be blocked",
    "access card may be blocked",
    "click to claim",
    "click here to claim",
    "you have been selected",
    "selected for a reward",
    "claim now",
    "verify your account immediately",
)

_PAYMENT_KEYWORDS: tuple[str, ...] = (
    "payment",
    "paid",
    "invoice",
    "receipt",
    "refund",
    "$",
    "order #",
)

_PROMOTION_KEYWORDS: tuple[str, ...] = (
    "% off",
    "percent off",
    "flash sale",
    "discount",
    "limited time",
    "shopping benefit",
    "sale this weekend",
)

_URGENT_KEYWORDS: tuple[str, ...] = (
    "urgent",
    "emergency",
    "asap",
    "right now",
    "call me back immediately",
    "call me back right now",
    "accident",
)

_FORWARD_KEYWORDS: tuple[str, ...] = (
    "fwd:",
    "forwarded message",
    "forward this to",
)

_EVENT_KEYWORDS: tuple[str, ...] = (
    "reminder",
    "appointment",
    "meeting",
    "rsvp",
)

_GREETING_KEYWORDS: tuple[str, ...] = (
    "hi",
    "hello",
    "hey",
)

_SPORTS_SOCIAL_KEYWORDS: tuple[str, ...] = (
    "match",
    "game last night",
    "score",
    "final",
    "the game",
)

_ACTION_REQUIRED_KEYWORDS: tuple[str, ...] = (
    "please confirm",
    "can you please",
    "could you please",
    "let me know",
    "rsvp",
)

_DOLLAR_AMOUNT_RE = re.compile(r"\$\s?\d")


def _contains_any(haystack: str, needles: tuple[str, ...]) -> bool:
    return any(needle in haystack for needle in needles)


def _clip(value: float) -> float:
    return max(0.0, min(1.0, value))


# Canonical, public set of every internal `topic` value `_classify_topic`
# can produce. This is the single source of truth for topic validation
# elsewhere (e.g. `router.policy` validates `UserOverride`/policy-mapping
# topic keys against this frozenset) so an unknown or misspelled topic
# string can never be accepted as a silently-dead personalization key.
# `topic` values are an internal classification vocabulary only -- this is
# never an output `message_type` set and must never be surfaced as one.
ALLOWED_TOPICS: frozenset[str] = frozenset(
    {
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
)


@dataclass(frozen=True)
class ClassificationSignals:
    """Independent, transparent classification signals for one message.

    `topic` is an internal, free-form coarse tag (e.g. `"scam_pattern"`,
    `"promotion"`, `"sports_social"`) used by `router.policy` to select an
    allowed `message_type` and as the personalization key for per-user
    policy overrides. It is never itself an output `message_type` and is
    never surfaced directly in a submission row.

    `action_required` is a separate intent signal (does this message seem
    to ask the recipient to do or confirm something) and is never mapped
    to an output `message_type` -- there is deliberately no `message_type`
    attribute on this class.
    """

    domain: str
    topic: str
    risk: float
    trust: float
    relevance: float
    urgency: float
    action_required: bool
    media_type: str | None
    media_id: str | None
    media_content_available: bool


def _classify_topic(text_lower: str, context: AssembledContext) -> str:
    """Deterministic, priority-ordered coarse topic classification. Earlier
    entries take priority when a message text matches more than one
    keyword table (e.g. a scam message using urgent-sounding pressure
    language is still `scam_pattern`, not `urgent`)."""
    if _contains_any(text_lower, _SCAM_KEYWORDS):
        return "scam_pattern"
    if _contains_any(text_lower, _URGENT_KEYWORDS):
        return "urgent"
    if _contains_any(text_lower, _PAYMENT_KEYWORDS) or _DOLLAR_AMOUNT_RE.search(text_lower):
        return "payment"
    if _contains_any(text_lower, _PROMOTION_KEYWORDS):
        return "promotion"
    if context.conversation_type == "business":
        return "business_update"
    if _contains_any(text_lower, _FORWARD_KEYWORDS):
        return "forward"
    if _contains_any(text_lower, _EVENT_KEYWORDS):
        return "event"
    if _contains_any(text_lower, _SPORTS_SOCIAL_KEYWORDS):
        return "sports_social"
    if text_lower.strip().rstrip("!.") in _GREETING_KEYWORDS:
        return "greeting"
    return "general"


def _classify_domain(context: AssembledContext) -> str:
    if context.conversation_type in {"business", "group", "personal"}:
        return context.conversation_type
    return "unknown"


def _compute_risk(text_lower: str, topic: str, context: AssembledContext) -> float:
    risk = 0.0
    if topic == "scam_pattern":
        risk += 0.6
    if context.business is not None:
        if not context.business.verified:
            risk += 0.2
        if context.business.domain_mismatch:
            risk += 0.2
    if any(signal.reported for signal in context.evidence if signal.reported):
        risk += 0.3
    return _clip(risk)


def _compute_trust(context: AssembledContext) -> float:
    trust = 0.5
    if context.business is not None:
        trust += 0.3 if context.business.verified else -0.2
        trust -= 0.3 if context.business.domain_mismatch else 0.0
    if context.relationship is not None:
        trust += 0.2 if context.relationship.is_recent else 0.0
        trust -= 0.05 if not context.relationship.allows_promotions else 0.0
    return _clip(trust)


def _compute_relevance(context: AssembledContext) -> float:
    relevance = 0.4
    if context.evidence:
        relevance += 0.3
    if context.relationship is not None and context.relationship.is_recent:
        relevance += 0.2
    if context.group is not None and context.group.is_member:
        relevance += 0.1
    return _clip(relevance)


def _compute_urgency(text_lower: str, topic: str) -> float:
    urgency = 0.15
    if topic == "urgent":
        urgency += 0.65
    if _contains_any(text_lower, _URGENT_KEYWORDS):
        urgency += 0.3
    return _clip(urgency)


def _compute_action_required(text_lower: str) -> bool:
    return _contains_any(text_lower, _ACTION_REQUIRED_KEYWORDS) or text_lower.strip().endswith("?")


def classify_signals(
    context: AssembledContext,
    media_type: str | None = None,
    media_id: str | None = None,
) -> ClassificationSignals:
    """Derive deterministic classification signals for `context`'s incoming
    message. `media_type`/`media_id` are optional explicit hints that a
    media reference exists for this message; when given, the returned
    signal always reports `media_content_available=False` -- this function
    never inspects, transcribes, or otherwise infers anything about actual
    media content (no OCR, no ASR, no ML/vision inference).
    """
    text_lower = (context.base.message_text or "").lower()

    domain = _classify_domain(context)
    topic = _classify_topic(text_lower, context)
    risk = _compute_risk(text_lower, topic, context)
    trust = _compute_trust(context)
    relevance = _compute_relevance(context)
    urgency = _compute_urgency(text_lower, topic)
    action_required = _compute_action_required(text_lower)

    return ClassificationSignals(
        domain=domain,
        topic=topic,
        risk=risk,
        trust=trust,
        relevance=relevance,
        urgency=urgency,
        action_required=action_required,
        media_type=media_type,
        media_id=media_id,
        media_content_available=media_type is None,
    )
