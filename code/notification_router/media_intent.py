from __future__ import annotations

from dataclasses import dataclass, replace

from notification_router.intent import (
    SemanticSignals,
    analyze_content,
)
from notification_router.media import MediaContent


@dataclass(frozen=True)
class MediaIntentAnalysis:
    merged: SemanticSignals
    caption: SemanticSignals | None
    extracted: SemanticSignals | None
    interpreted_text: str
    dominant_source: str
    status: str
    agreement: float
    conflicts: tuple[str, ...]
    confidence_cap: float


def _provenance(status: str) -> str:
    return {
        "ocr_extracted": "ocr",
        "vision_extracted": "vision",
        "transcript_extracted": "transcript",
        "metadata_only": "metadata",
        "missing": "metadata",
    }.get(status, "text")


def analyze_media_intent(
    media: MediaContent,
    conversation_type: str,
) -> MediaIntentAnalysis:
    merged = analyze_content(
        media.text,
        conversation_type,
        provenance=_provenance(media.status),
    )
    if not media.media_type:
        return MediaIntentAnalysis(
            merged=merged,
            caption=None,
            extracted=None,
            interpreted_text=media.text,
            dominant_source="text",
            status="complete" if media.text else "missing",
            agreement=1.0,
            conflicts=(),
            confidence_cap=1.0,
        )

    caption = (
        analyze_content(
            media.caption_text,
            conversation_type,
            provenance="caption",
        )
        if media.caption_text
        else None
    )
    extracted = (
        analyze_content(
            media.extracted_text,
            conversation_type,
            provenance=_provenance(media.status),
        )
        if media.extracted_text
        else None
    )
    if caption is None or extracted is None:
        available = caption or extracted
        return MediaIntentAnalysis(
            merged=merged,
            caption=caption,
            extracted=extracted,
            interpreted_text=media.caption_text or media.extracted_text,
            dominant_source=(
                "caption"
                if caption is not None
                else ("ocr" if media.media_type == "image" else "transcript")
                if extracted is not None
                else "metadata"
            ),
            status="partial" if available else "missing",
            agreement=0.5 if caption or extracted else 0.0,
            conflicts=(),
            confidence_cap=media.confidence_cap,
        )

    caption_strength = caption.extraction_confidence * 0.9
    extracted_strength = (
        extracted.extraction_confidence
        * max(media.extraction_confidence, 0.2)
    )
    extracted_source = (
        "vision"
        if media.visual_summary
        else "ocr"
        if media.media_type == "image"
        else "transcript"
    )
    if extracted_strength < 0.25 and caption_strength >= 0.45:
        dominant = caption
        dominant_source = "caption"
        interpreted_text = media.caption_text
    elif extracted_strength > caption_strength + 0.15:
        dominant = extracted
        dominant_source = extracted_source
        interpreted_text = media.extracted_text
    else:
        dominant = None
        dominant_source = "fused"
        interpreted_text = media.text

    checks = [
        caption.primary_type == extracted.primary_type,
        caption.scam_indicator == extracted.scam_indicator,
        caption.is_promotion == extracted.is_promotion,
        caption.requested_action == extracted.requested_action,
    ]
    conflicts = []
    if (
        caption.primary_type
        and extracted.primary_type
        and caption.primary_type != extracted.primary_type
    ):
        conflicts.append("message_type")
    if caption.scam_indicator != extracted.scam_indicator:
        conflicts.append("risk")
    if caption.is_promotion != extracted.is_promotion:
        conflicts.append("promotion")
    if (
        caption.requested_action
        and extracted.requested_action
        and caption.requested_action != extracted.requested_action
    ):
        conflicts.append("requested_action")

    agreement = sum(checks) / len(checks)
    ambiguity_values = list(merged.ambiguities)
    if conflicts:
        ambiguity_values.extend(
            f"cross_modal_{conflict}_conflict"
            for conflict in conflicts
        )
    if extracted_strength < 0.25:
        ambiguity_values.append("low_quality_extracted_content")

    resolved = merged
    if dominant is not None:
        resolved = replace(
            merged,
            primary_type=dominant.primary_type,
            is_promotion=(
                dominant.is_promotion
                if caption.is_promotion != extracted.is_promotion
                else merged.is_promotion
            ),
            is_payment=(
                dominant.is_payment
                if caption.is_payment != extracted.is_payment
                else merged.is_payment
            ),
            requested_action=(
                dominant.requested_action
                if (
                    caption.requested_action
                    != extracted.requested_action
                )
                else merged.requested_action
            ),
        )
    interpretation_confidence = min(
        resolved.extraction_confidence,
        max(caption_strength, extracted_strength)
        if dominant is not None
        else (caption_strength + extracted_strength) / 2,
    )
    resolved = replace(
        resolved,
        ambiguities=tuple(dict.fromkeys(ambiguity_values)),
        extraction_confidence=round(interpretation_confidence, 3),
        provenance=f"media_fusion:{dominant_source}",
    )
    confidence_cap = media.confidence_cap
    if conflicts:
        confidence_cap = min(
            confidence_cap,
            0.62 if "risk" in conflicts else 0.68,
        )
    return MediaIntentAnalysis(
        merged=resolved,
        caption=caption,
        extracted=extracted,
        interpreted_text=interpreted_text,
        dominant_source=dominant_source,
        status="conflicting" if conflicts else "complete",
        agreement=round(agreement, 3),
        conflicts=tuple(conflicts),
        confidence_cap=confidence_cap,
    )
