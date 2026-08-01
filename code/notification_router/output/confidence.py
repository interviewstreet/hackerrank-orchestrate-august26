"""Deterministic confidence scoring and conservative media calibration."""

from __future__ import annotations

from notification_router.models import MessageType


def contextual_confidence(
    *,
    base_confidence: float,
    rule: str,
    message_type: MessageType,
    safety_confidence: float = 0.0,
) -> float:
    """Calibrate by rule strength without pretending ambiguous cases are certain."""
    confidence = base_confidence
    if rule == "safety_override":
        confidence = max(confidence, safety_confidence)
    elif rule == "promotion_opt_out":
        confidence = max(confidence, 0.92)
    elif rule == "direct_request":
        confidence = max(confidence, 0.90)
    elif rule == "urgent_override":
        confidence = max(confidence, 0.92)
    elif rule == "promotion_digest":
        confidence = max(0.75, min(confidence, 0.88))
    elif rule == "quiet_hours":
        confidence = min(confidence, 0.82)
    if message_type == MessageType.UNKNOWN:
        confidence = min(confidence, 0.72)
    return round(confidence, 2)


def media_confidence(
    confidence: float,
    *,
    media_type: str,
    status: str,
    quality: float,
    conflict: bool,
    message_type: MessageType,
) -> float:
    """Cap confidence when extracted media is missing, weak, or contradictory."""
    if media_type == "text":
        return round(confidence, 2)
    if status in {"empty", "error"}:
        confidence = min(confidence, 0.72)
    elif conflict:
        confidence = min(confidence, 0.84)
    elif quality < 0.45:
        confidence = min(confidence, 0.80)
    elif message_type == MessageType.UNKNOWN:
        confidence = min(confidence, 0.76)
    return round(confidence, 2)
