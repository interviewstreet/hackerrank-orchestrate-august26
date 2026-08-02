"""
decision_engine.py

Responsible ONLY for converting the outputs of previous modules into
the final notification routing decision.

This module performs pure, deterministic decision-making over the
public fields exposed by ScoringResult (scorer.py) and ReasoningResult
(reasoner.py). It does NOT access the Dataset, read CSV files, perform
lookups, retrieve history, process media, perform OCR, perform speech
recognition, call Gemini, call LLMs, use machine learning, calculate
scores, perform reasoning, modify upstream data, execute workflows, or
send notifications.

Given a ScoringResult and a ReasoningResult, DecisionEngine is the
ONLY module authorized to decide whether a message should be routed
to NOTIFY, DIGEST, or MUTE. It returns a DecisionResult containing the
final Decision, a human-readable DecisionExplanation, and a concise
DecisionSummary. DecisionEngine is fully deterministic: identical
inputs always produce identical outputs, with no randomness,
timestamps, or side effects involved.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from reasoner import ReasoningResult
from scorer import ScoringResult


class Decision(Enum):
    """
    The final routing outcome for a message.

    Values:
        NOTIFY: The message should be delivered immediately.
        DIGEST: The message should be batched into a periodic digest.
        MUTE: The message should be suppressed entirely.
    """

    NOTIFY = "notify"
    DIGEST = "digest"
    MUTE = "mute"


@dataclass
class DecisionExplanation:
    """
    A human-readable explanation of exactly why a decision was made.

    Attributes:
        decision: The final routing decision.
        rule_applied: The name of the rule that produced the decision
            (e.g. "Muted Group Override", "Notify Threshold").
        override_applied: Whether a deterministic override rule
            produced the decision, bypassing threshold evaluation.
        explanation: A human-readable sentence explaining the rule and
            its outcome. Contains no confidence values or
            probabilities.
    """

    decision: Decision
    rule_applied: str
    override_applied: bool
    explanation: str


@dataclass
class DecisionSummary:
    """
    Concise, high-level facts about the final decision.

    Attributes:
        decision: The final routing decision.
        normalized_score: The normalized 0-100 score that informed the
            decision.
        override_applied: Whether a deterministic override rule
            produced the decision.
        rule_name: The name of the rule that produced the decision.
    """

    decision: Decision
    normalized_score: float
    override_applied: bool
    rule_name: str


@dataclass
class DecisionResult:
    """
    Complete decision output for a single message.

    Attributes:
        decision: The final routing decision.
        explanation: The detailed explanation of the decision.
        summary: The concise, high-level summary of the decision.
    """

    decision: Decision
    explanation: DecisionExplanation
    summary: DecisionSummary


class DecisionEngine:
    """
    Converts scoring and reasoning outputs into the final notification
    routing decision.

    This class performs pure, deterministic decision-making. It does
    not access the Dataset, perform lookups, retrieve history, process
    media, calculate scores, or perform reasoning. DecisionEngine is
    the only module authorized to produce a NOTIFY/DIGEST/MUTE
    decision.
    """

    #: Normalized score at or above which a message is routed to
    #: NOTIFY, absent an override.
    NOTIFY_THRESHOLD: float = 70.0

    #: Normalized score at or above which a message is routed to
    #: DIGEST, absent an override. Scores below this fall through to
    #: MUTE.
    DIGEST_THRESHOLD: float = 40.0

    #: Centralized rule names, used in both DecisionExplanation and
    #: DecisionSummary to avoid repeated string literals.
    RULE_MUTED_GROUP_OVERRIDE: str = "Muted Group Override"
    RULE_NOTIFY_THRESHOLD: str = "Notify Threshold"
    RULE_DIGEST_THRESHOLD: str = "Digest Threshold"
    RULE_MUTE_FALLBACK: str = "Mute Fallback"

    def decide(
        self,
        scoring: ScoringResult,
        reasoning: ReasoningResult,
    ) -> DecisionResult:
        """
        Produce the final routing decision for a single message.

        Args:
            scoring: The ScoringResult produced by Scorer.
            reasoning: The ReasoningResult produced by Reasoner.

        Returns:
            DecisionResult: The final decision, its explanation, and
                its summary.
        """
        override_decision, override_rule = self._apply_override_rules(reasoning)

        if override_decision is not None:
            decision = override_decision
            rule_applied = override_rule
            override_applied = True
        else:
            decision, rule_applied = self._apply_thresholds(scoring)
            override_applied = False

        explanation = self._build_explanation(
            decision=decision,
            rule_applied=rule_applied,
            override_applied=override_applied,
            reasoning=reasoning,
        )
        summary = self._build_summary(
            decision=decision,
            normalized_score=scoring.normalized_score,
            override_applied=override_applied,
            rule_applied=rule_applied,
        )

        return DecisionResult(
            decision=decision,
            explanation=explanation,
            summary=summary,
        )

    def _apply_override_rules(
        self, reasoning: ReasoningResult
    ) -> tuple[Decision | None, str]:
        """
        Evaluate deterministic override rules that bypass threshold
        evaluation entirely.

        Override rules execute before threshold evaluation. If any
        override rule matches, its decision takes precedence
        regardless of the normalized score.

        Args:
            reasoning: The ReasoningResult holding the high-level
                ReasoningSummary.

        Returns:
            tuple[Decision | None, str]: The overriding decision and
                the rule name that produced it, or (None, "") if no
                override rule matched.
        """
        summary = reasoning.summary

        if summary is not None and summary.group_is_muted:
            return Decision.MUTE, self.RULE_MUTED_GROUP_OVERRIDE

        return None, ""

    def _apply_thresholds(self, scoring: ScoringResult) -> tuple[Decision, str]:
        """
        Evaluate the centralized score thresholds to determine the
        decision when no override rule has matched.

        Args:
            scoring: The ScoringResult holding the normalized score.

        Returns:
            tuple[Decision, str]: The threshold-derived decision and
                the rule name that produced it.
        """
        normalized_score = scoring.normalized_score

        if normalized_score >= self.NOTIFY_THRESHOLD:
            return Decision.NOTIFY, self.RULE_NOTIFY_THRESHOLD

        if normalized_score >= self.DIGEST_THRESHOLD:
            return Decision.DIGEST, self.RULE_DIGEST_THRESHOLD

        return Decision.MUTE, self.RULE_MUTE_FALLBACK

    def _build_explanation(
        self,
        decision: Decision,
        rule_applied: str,
        override_applied: bool,
        reasoning: ReasoningResult,
    ) -> DecisionExplanation:
        """
        Build a human-readable explanation of the decision.

        Args:
            decision: The final routing decision.
            rule_applied: The name of the rule that produced the
                decision.
            override_applied: Whether an override rule produced the
                decision.
            reasoning: The ReasoningResult, used to enrich override
                explanations with the underlying fact.

        Returns:
            DecisionExplanation: The detailed explanation.
        """
        if override_applied:
            explanation_text = self._build_override_explanation(
                rule_applied, reasoning
            )
        else:
            explanation_text = self._build_threshold_explanation(rule_applied)

        return DecisionExplanation(
            decision=decision,
            rule_applied=rule_applied,
            override_applied=override_applied,
            explanation=explanation_text,
        )

    def _build_override_explanation(
        self, rule_applied: str, reasoning: ReasoningResult
    ) -> str:
        """
        Build explanation text for an override-driven decision.

        Args:
            rule_applied: The name of the override rule that produced
                the decision.
            reasoning: The ReasoningResult holding the underlying
                fact that triggered the override.

        Returns:
            str: A human-readable explanation of the override.
        """
        if rule_applied == self.RULE_MUTED_GROUP_OVERRIDE:
            return (
                "The receiving user has muted this group. The "
                "notification is therefore routed to Mute without "
                "considering score."
            )

        return f"Override rule '{rule_applied}' applied without considering score."

    def _build_threshold_explanation(self, rule_applied: str) -> str:
        """
        Build explanation text for a threshold-driven decision.

        Args:
            rule_applied: The name of the threshold rule that produced
                the decision.

        Returns:
            str: A human-readable explanation of the threshold match.
        """
        if rule_applied == self.RULE_NOTIFY_THRESHOLD:
            return (
                "No override applied; the normalized score met or "
                "exceeded the Notify threshold."
            )

        if rule_applied == self.RULE_DIGEST_THRESHOLD:
            return (
                "No override applied; the normalized score met or "
                "exceeded the Digest threshold."
            )

        return (
            "No override applied; the normalized score fell below the "
            "Digest threshold, so the notification is routed to Mute."
        )

    def _build_summary(
        self,
        decision: Decision,
        normalized_score: float,
        override_applied: bool,
        rule_applied: str,
    ) -> DecisionSummary:
        """
        Build a concise, high-level summary of the decision.

        Args:
            decision: The final routing decision.
            normalized_score: The normalized 0-100 score that informed
                the decision.
            override_applied: Whether an override rule produced the
                decision.
            rule_applied: The name of the rule that produced the
                decision.

        Returns:
            DecisionSummary: The concise decision summary.
        """
        return DecisionSummary(
            decision=decision,
            normalized_score=normalized_score,
            override_applied=override_applied,
            rule_name=rule_applied,
        )