"""
scorer.py

Responsible ONLY for converting deterministic reasoning signals into
weighted numerical scores.

This module performs pure, deterministic scoring over the public
fields exposed by MessageContext (context_builder.py), RetrievedContext
(retriever.py), ProcessedMedia (media_processor.py), and
ReasoningResult (reasoner.py). It does NOT access the Dataset, read
CSVs, perform lookups, retrieve history, perform OCR, call Gemini, use
LLMs, classify messages, decide Notify/Digest/Mute, or execute any
workflow action.

Given a MessageContext, a RetrievedContext, a ProcessedMedia object,
and a ReasoningResult, Scorer returns a ScoringResult containing an
itemized ScoreBreakdown and a bounded 0-100 normalized_score. Scorer
is fully deterministic: identical inputs always produce identical
outputs, with no machine learning, probabilities, confidence
estimation, randomness, or decision-making involved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from context_builder import MessageContext
from media_processor import ProcessedMedia
from reasoner import ReasoningResult, ReasoningSignal
from retriever import RetrievedContext


@dataclass
class ScoreComponent:
    """
    A single, explainable contribution to the overall score.

    Attributes:
        name: A short, stable identifier for this component (e.g.
            "business_relationship_exists").
        weight: The numeric contribution of this component to the
            total score. May be positive, negative, or zero.
        explanation: A human-readable sentence explaining how this
            contribution was derived, suitable for logging or display.
    """

    name: str
    weight: float
    explanation: str


@dataclass
class ScoreBreakdown:
    """
    The full itemized set of score components and their sum.

    Attributes:
        components: Every ScoreComponent contributing to the total.
        total_score: The raw, unbounded sum of all component weights.
    """

    components: list[ScoreComponent] = field(default_factory=list)
    total_score: float = 0.0


@dataclass
class ScoringResult:
    """
    Complete scoring output for a single message.

    Attributes:
        breakdown: The itemized score breakdown.
        normalized_score: The bounded 0-100 scale representation of
            total_score.
    """

    breakdown: ScoreBreakdown
    normalized_score: float


class Scorer:
    """
    Converts deterministic reasoning signals into weighted numerical
    scores.

    This class performs pure, deterministic arithmetic over the public
    fields exposed by MessageContext, RetrievedContext, ProcessedMedia,
    and ReasoningResult. It does not access the Dataset, perform
    lookups, retrieve history, process media, classify messages, or
    make any Notify/Digest/Mute decision. Scorer remains completely
    independent from DecisionEngine.
    """

    #: Centralized weight mapping for boolean-valued reasoning
    #: signals. A signal whose value is True contributes its
    #: configured weight; a signal whose value is False (or missing)
    #: contributes 0.0. Positive weights favor notification relevance;
    #: negative weights favor suppression.
    SIGNAL_WEIGHTS: dict[str, float] = {
        "sender_identified": 5.0,
        "is_business_conversation": 5.0,
        "business_relationship_exists": 10.0,
        "is_group_conversation": -5.0,
        "group_membership_known": 5.0,
        "group_is_muted": -20.0,
        "similar_history_exists": 10.0,
        "prior_engagement_observed": 15.0,
        "has_media": 5.0,
    }

    #: Centralized weight mapping for the categorical
    #: historical_activity_level signal.
    HISTORY_ACTIVITY_WEIGHTS: dict[str, float] = {
        "none": 0.0,
        "low": 5.0,
        "moderate": 10.0,
        "high": 15.0,
    }

    def score(
        self,
        context: MessageContext,
        retrieved: RetrievedContext,
        media: ProcessedMedia,
        reasoning: ReasoningResult,
    ) -> ScoringResult:
        """
        Produce a weighted score for a single message.

        Args:
            context: The MessageContext produced by ContextBuilder.
            retrieved: The RetrievedContext produced by Retriever.
            media: The ProcessedMedia produced by MediaProcessor.
            reasoning: The ReasoningResult produced by Reasoner.

        Returns:
            ScoringResult: The itemized score breakdown and its
                normalized 0-100 representation.
        """
        signals = reasoning.signals

        components: list[ScoreComponent] = [
            *self._score_sender(signals),
            *self._score_business(signals),
            *self._score_group(signals),
            *self._score_history(signals),
            *self._score_media(signals),
        ]

        total_score = self._calculate_total(components)
        breakdown = ScoreBreakdown(components=components, total_score=total_score)
        normalized_score = self._normalize_score(total_score)

        return ScoringResult(breakdown=breakdown, normalized_score=normalized_score)

    def _score_sender(self, signals: list[ReasoningSignal]) -> list[ScoreComponent]:
        """
        Score facts about the message's sender identification.

        Args:
            signals: The full list of reasoning signals.

        Returns:
            list[ScoreComponent]: Score components for sender facts.
        """
        return [self._score_boolean_signal(signals, "sender_identified")]

    def _score_business(self, signals: list[ReasoningSignal]) -> list[ScoreComponent]:
        """
        Score facts about the message's business relationship.

        Args:
            signals: The full list of reasoning signals.

        Returns:
            list[ScoreComponent]: Score components for business facts.
        """
        return [
            self._score_boolean_signal(signals, "is_business_conversation"),
            self._score_boolean_signal(signals, "business_relationship_exists"),
        ]

    def _score_group(self, signals: list[ReasoningSignal]) -> list[ScoreComponent]:
        """
        Score facts about the message's group relationship and mute
        status.

        Args:
            signals: The full list of reasoning signals.

        Returns:
            list[ScoreComponent]: Score components for group facts.
        """
        return [
            self._score_boolean_signal(signals, "is_group_conversation"),
            self._score_boolean_signal(signals, "group_membership_known"),
            self._score_boolean_signal(signals, "group_is_muted"),
        ]

    def _score_history(self, signals: list[ReasoningSignal]) -> list[ScoreComponent]:
        """
        Score facts about the receiving user's historical activity and
        engagement.

        Args:
            signals: The full list of reasoning signals.

        Returns:
            list[ScoreComponent]: Score components for historical
                facts.
        """
        activity_level = str(
            self._get_signal_value(signals, "historical_activity_level", "none")
        )
        activity_weight = self.HISTORY_ACTIVITY_WEIGHTS.get(activity_level, 0.0)

        activity_component = ScoreComponent(
            name="historical_activity_level",
            weight=activity_weight,
            explanation=(
                f"Historical activity level '{activity_level}' contributes "
                f"{activity_weight} points."
            ),
        )

        return [
            activity_component,
            self._score_boolean_signal(signals, "similar_history_exists"),
            self._score_boolean_signal(signals, "prior_engagement_observed"),
        ]

    def _score_media(self, signals: list[ReasoningSignal]) -> list[ScoreComponent]:
        """
        Score facts about the message's processed media.

        Args:
            signals: The full list of reasoning signals.

        Returns:
            list[ScoreComponent]: Score components for media facts.
        """
        return [self._score_boolean_signal(signals, "has_media")]

    def _score_boolean_signal(
        self, signals: list[ReasoningSignal], signal_name: str
    ) -> ScoreComponent:
        """
        Build a ScoreComponent for a boolean-valued reasoning signal
        using the centralized SIGNAL_WEIGHTS mapping.

        Args:
            signals: The full list of reasoning signals.
            signal_name: The name of the signal to score.

        Returns:
            ScoreComponent: The configured weight if the signal's
                value is truthy, otherwise 0.0.
        """
        configured_weight = self.SIGNAL_WEIGHTS.get(signal_name, 0.0)
        signal_value = self._get_signal_value(signals, signal_name, False)
        applied_weight = configured_weight if bool(signal_value) else 0.0

        explanation = (
            f"Signal '{signal_name}' is {bool(signal_value)}, contributing "
            f"{applied_weight} of a possible {configured_weight} points."
        )

        return ScoreComponent(
            name=signal_name,
            weight=applied_weight,
            explanation=explanation,
        )

    def _calculate_total(self, components: list[ScoreComponent]) -> float:
        """
        Sum every component's weight into a raw, unbounded total.

        Args:
            components: The full list of score components.

        Returns:
            float: The sum of all component weights.
        """
        return sum(component.weight for component in components)

    def _normalize_score(self, total_score: float) -> float:
        """
        Convert a raw total score into a bounded 0-100 scale.

        The bounds are derived deterministically from SIGNAL_WEIGHTS
        and HISTORY_ACTIVITY_WEIGHTS: the minimum possible score is
        the sum of all negative weights, and the maximum possible
        score is the sum of all positive weights. total_score is
        linearly rescaled into this range and clamped to [0, 100].

        Args:
            total_score: The raw, unbounded total score.

        Returns:
            float: The normalized score, bounded to [0.0, 100.0].
        """
        minimum_possible, maximum_possible = self._score_bounds()

        if maximum_possible == minimum_possible:
            return 0.0

        scaled = (total_score - minimum_possible) / (maximum_possible - minimum_possible)
        normalized = scaled * 100.0

        return max(0.0, min(100.0, normalized))

    def _score_bounds(self) -> tuple[float, float]:
        """
        Compute the deterministic minimum and maximum possible raw
        scores from the centralized weight mappings.

        Returns:
            tuple[float, float]: (minimum_possible, maximum_possible).
        """
        boolean_weights = self.SIGNAL_WEIGHTS.values()
        activity_weights = self.HISTORY_ACTIVITY_WEIGHTS.values()

        minimum_possible = sum(weight for weight in boolean_weights if weight < 0.0)
        maximum_possible = sum(
            weight for weight in boolean_weights if weight > 0.0
        ) + max(activity_weights, default=0.0)

        return minimum_possible, maximum_possible

    @staticmethod
    def _get_signal_value(
        signals: list[ReasoningSignal], name: str, default: Any
    ) -> Any:
        """
        Find the value of the first signal matching a given name.

        Args:
            signals: The signals to search.
            name: The signal name to look for.
            default: The value to return if no matching signal is
                found.

        Returns:
            Any: The matching signal's value, or default.
        """
        for signal in signals:
            if signal.name == name:
                return signal.value

        return default