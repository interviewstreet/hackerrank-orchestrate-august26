from __future__ import annotations

from dataclasses import dataclass

from notification_router.features import ContextFeatures
from notification_router.intent import SemanticSignals
from notification_router.media import MediaContent
from notification_router.media_intent import MediaIntentAnalysis


@dataclass(frozen=True)
class UncertaintyAssessment:
    score: float
    confidence_penalty: float
    confidence_cap: float
    reasons: tuple[str, ...]


def assess_uncertainty(
    media: MediaContent,
    media_intent: MediaIntentAnalysis,
    semantic: SemanticSignals,
    context: ContextFeatures,
) -> UncertaintyAssessment:
    penalty = 0.0
    cap = min(
        0.95,
        media_intent.confidence_cap,
        max(0.5, semantic.extraction_confidence + 0.1),
    )
    reasons: list[str] = []

    if not media_intent.interpreted_text.strip():
        cap = min(cap, 0.58)
        reasons.append("missing_content")
    if media.media_type and media_intent.status == "partial":
        penalty += 0.04
        reasons.append("partial_media_interpretation")
    if media.status in {"missing", "metadata_only"}:
        penalty += 0.08
        cap = min(cap, 0.65)
        reasons.append("media_fallback")
    if media.media_type and media.extraction_confidence < 0.4:
        penalty += 0.06
        cap = min(cap, 0.7)
        reasons.append("low_media_quality")
    if media_intent.conflicts:
        penalty += 0.1
        reasons.append("cross_modal_conflict")
    elif media.media_type and media_intent.agreement < 0.5:
        penalty += 0.05
        reasons.append("weak_cross_modal_agreement")
    if semantic.ambiguities:
        penalty += min(0.12, len(semantic.ambiguities) * 0.04)
        reasons.append("semantic_ambiguity")
    if context.context_coverage < 0.5:
        penalty += 0.05
        cap = min(cap, 0.78)
        reasons.append("sparse_context")

    penalty = min(penalty, 0.3)
    return UncertaintyAssessment(
        score=round(min(1.0, penalty / 0.3), 3),
        confidence_penalty=round(penalty, 3),
        confidence_cap=round(cap, 3),
        reasons=tuple(reasons),
    )
