from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ActionScores:
    notify: float
    digest: float
    mute: float

    def for_action(self, action: str) -> float:
        return getattr(self, action)


@dataclass(frozen=True)
class ConfidenceBreakdown:
    value: float
    action_margin: float
    evidence_strength: float
    context_coverage: float
    missing_content: bool
    uncertainty_penalty: float = 0.0
    confidence_cap: float = 0.95


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def score_actions(
    urgency: float,
    usefulness: float,
    risk: float,
    is_promotion: bool,
    forwarded_count: int,
) -> ActionScores:
    positive_usefulness = max(usefulness, 0.0)
    negative_usefulness = max(-usefulness, 0.0)
    notify = (
        urgency
        + positive_usefulness * 0.25
        - negative_usefulness * 0.5
        - risk * 0.7
    )
    digest = (
        0.35
        + positive_usefulness * 0.4
        - negative_usefulness * 0.2
        - urgency * 0.15
        - risk * 0.4
    )
    mute = 0.15 + risk + negative_usefulness

    if is_promotion:
        digest += 0.1
        if usefulness < 0:
            mute += 0.25
    if forwarded_count >= 5:
        mute += 0.15

    return ActionScores(
        notify=round(notify, 4),
        digest=round(digest, 4),
        mute=round(mute, 4),
    )


def calibrate_confidence(
    action: str,
    scores: ActionScores,
    evidence_strength: float,
    context_coverage: float,
    has_content: bool,
    urgency: float,
    risk: float,
    uncertainty_penalty: float = 0.0,
    confidence_cap: float = 0.95,
) -> ConfidenceBreakdown:
    selected_score = scores.for_action(action)
    alternatives = [
        score
        for candidate, score in (
            ("notify", scores.notify),
            ("digest", scores.digest),
            ("mute", scores.mute),
        )
        if candidate != action
    ]
    margin = selected_score - max(alternatives)
    margin_strength = _clamp(max(margin, 0.0) / 0.5, 0.0, 1.0)

    confidence = (
        0.55
        + margin_strength * 0.25
        + _clamp(evidence_strength, 0.0, 1.0) * 0.1
        + _clamp(context_coverage, 0.0, 1.0) * 0.1
    )
    if evidence_strength == 0:
        confidence -= 0.03
    if action == "mute" and risk >= 0.8:
        confidence += 0.12
    if urgency >= 0.35 and risk >= 0.5:
        confidence -= 0.1
    if not has_content:
        confidence = min(confidence - 0.12, 0.6)
    confidence -= _clamp(uncertainty_penalty, 0.0, 0.4)
    confidence = min(confidence, _clamp(confidence_cap, 0.45, 0.95))

    return ConfidenceBreakdown(
        value=round(_clamp(confidence, 0.45, 0.95), 2),
        action_margin=round(margin, 4),
        evidence_strength=round(evidence_strength, 4),
        context_coverage=round(context_coverage, 4),
        missing_content=not has_content,
        uncertainty_penalty=round(uncertainty_penalty, 4),
        confidence_cap=round(confidence_cap, 4),
    )
