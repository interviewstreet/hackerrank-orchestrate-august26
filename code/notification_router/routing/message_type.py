"""Independent allowed-value message-type classifier."""

from __future__ import annotations

import re

from notification_router.data.indexes import MessageContext
from notification_router.features.metadata import MetadataFeatures
from notification_router.features.text import normalize_text
from notification_router.models import MessageType
from notification_router.safety.detector import SafetyAssessment

FORWARD_PATTERN = re.compile(
    r"\b(fwd(?: as received)?|forward(?:ed)?|share (?:this )?(?:in|with) all groups|"
    r"send this to \d+|missing person|market note|sharing research links)\b"
)
GREETING_PATTERN = re.compile(
    r"\b(good morning|good evening|good night|have a blessed day|stay positive|"
    r"keep smiling|share blessings)\b"
)
PROMOTION_PATTERN = re.compile(
    r"\b(sale|discount|\d+% off|cashback|coupon|promo|selling|"
    r"pickup (?:is )?near|dm (?:me )?(?:if|for)|itinerary|per person|unsubscribe|reply stop|"
    r"selected products|shopping offer|limited offer|special offer|exclusive offer|"
    r"if you still want it|kept .* aside|show it to someone else)\b"
)
PAYMENT_PATTERN = re.compile(
    r"\b(invoice|bill|dues?|emi|payment due|amount due|maintenance (?:fee|payment)|"
    r"pay by|card payment|bank transfer|card statement|payment date|fee receipt)\b"
)
EVENT_PATTERN = re.compile(
    r"\b(appointment|meeting|review|registrations?|register|school|bus|circular|consent|"
    r"event|cultural night|form|booking|scheduled|schedule|timing|field[- ]trip|rsvp)\b"
)
SCHEDULED_EVENT_PATTERN = re.compile(
    r"\b(appointment|meeting|school|bus|circular|field[- ]trip|booking|scheduled|schedule)\b"
)
BUSINESS_UPDATE_PATTERN = re.compile(
    r"\b(order|delivery|packed|local hub|refund|shipment|account update|card update|"
    r"feedback|experience|pickup details|prescription|claim details|safety advisory|"
    r"never ask|report suspicious)\b"
)
ADVISORY_UPDATE_PATTERN = re.compile(
    r"\b(safety advisory|never ask|report suspicious|do not share|don't share)\b"
)
URGENT_PATTERN = re.compile(
    r"\b(urgent|emergency|immediately|right now|now|eod|within \d+|"
    r"\d+ mins? max|cannot wait|can't wait|alert threshold|incident bridge|"
    r"before client|fill drinking water now)\b"
)
CASUAL_PATTERN = re.compile(
    r"\b(had dinner|have dinner|match tonight|call me|can you call|coming today|"
    r"talk tomorrow|nothing dramatic|nothing urgent|no rush|cricket highlights|"
    r"kal milte|dinner.*plan|baad me confirm|plan discuss|poll)\b"
)


def _known_personal_sender(context: MessageContext) -> bool:
    sender_id = context.message["sender_user_id"]
    return any(item.message["sender_user_id"] == sender_id for item in context.historical_messages)


def classify_message_type(
    context: MessageContext,
    text: str,
    metadata: MetadataFeatures,
    safety: SafetyAssessment,
) -> MessageType:
    """Classify independently from the final routing action."""
    normalized = normalize_text(text)
    if safety.scam:
        return MessageType.SCAM
    if safety.spam:
        return MessageType.SPAM
    if FORWARD_PATTERN.search(normalized):
        return MessageType.FORWARD
    if GREETING_PATTERN.search(normalized):
        return MessageType.GREETING
    promotion = bool(PROMOTION_PATTERN.search(normalized))
    if (
        context.message["conversation_type"] == "personal"
        and not _known_personal_sender(context)
    ):
        return MessageType.UNKNOWN

    urgent = bool(URGENT_PATTERN.search(normalized)) or metadata.urgent_language
    direct_dependency = metadata.direct_mention and metadata.action_request
    if PAYMENT_PATTERN.search(normalized):
        return MessageType.PAYMENT
    operational_deadline = (
        urgent
        and metadata.action_request
        and not metadata.negative_urgency
        and context.message["conversation_type"] != "business"
        and not SCHEDULED_EVENT_PATTERN.search(normalized)
    )
    if operational_deadline:
        return MessageType.URGENT
    if promotion:
        return MessageType.PROMOTION
    if urgent and direct_dependency and not metadata.negative_urgency:
        return MessageType.URGENT
    if EVENT_PATTERN.search(normalized):
        return MessageType.EVENT
    if ADVISORY_UPDATE_PATTERN.search(normalized):
        return MessageType.BUSINESS_UPDATE
    if BUSINESS_UPDATE_PATTERN.search(normalized):
        return MessageType.BUSINESS_UPDATE
    if urgent and not metadata.negative_urgency:
        return MessageType.URGENT
    if context.message["conversation_type"] == "business":
        return MessageType.BUSINESS_UPDATE
    if CASUAL_PATTERN.search(normalized) or direct_dependency:
        return MessageType.PERSONAL
    if context.message["conversation_type"] == "personal" and _known_personal_sender(context):
        return MessageType.PERSONAL
    return MessageType.UNKNOWN
