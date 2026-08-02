"""
reasoner.py

Responsible ONLY for interpreting already-assembled context, retrieved
evidence, and processed media into structured, human-readable
reasoning signals.

This module performs pure interpretation over the public fields
exposed by MessageContext (context_builder.py), RetrievedContext
(retriever.py), and ProcessedMedia (media_processor.py). It does NOT
access the Dataset, read CSVs, perform lookups, retrieve history,
perform OCR, perform speech recognition, call Gemini, use LLMs,
classify messages, predict notify/digest/mute outcomes, or compute
confidence, urgency, priority, or scores of any kind.

Given a MessageContext, a RetrievedContext, and a ProcessedMedia
object, Reasoner returns a ReasoningResult containing a list of
explainable ReasoningSignal objects and a high-level ReasoningSummary.
Reasoner is fully deterministic: identical inputs always produce
identical outputs, with no timestamps, randomness, current time, or
global state involved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from context_builder import MessageContext
from media_processor import ProcessedMedia
from retriever import RetrievedContext

#: Signal value type. Every reasoning signal resolves to one of these
#: simple, directly-loggable types.
SignalValue = bool | str | int

#: Source labels identifying which upstream object a signal was
#: derived from. Centralized here to avoid repeated string literals
#: and typo risk.
MESSAGE_CONTEXT_SOURCE = "MessageContext"
RETRIEVED_CONTEXT_SOURCE = "RetrievedContext"
PROCESSED_MEDIA_SOURCE = "ProcessedMedia"


@dataclass
class ReasoningSignal:
    """
    A single, explainable interpretation derived from assembled
    context, evidence, or media metadata.

    Attributes:
        name: A short, stable identifier for this signal (e.g.
            "sender_identified").
        value: The interpreted value of this signal, always a bool,
            str, or int so downstream modules can consume it directly.
        source: The upstream object this signal was derived from
            (see MESSAGE_CONTEXT_SOURCE, RETRIEVED_CONTEXT_SOURCE,
            PROCESSED_MEDIA_SOURCE).
        explanation: A human-readable sentence explaining how this
            signal was derived, suitable for logging or display.
    """

    name: str
    value: SignalValue
    source: str
    explanation: str


@dataclass
class ReasoningSummary:
    """
    High-level, interpreted facts distilled from the full set of
    reasoning signals.

    This dataclass intentionally contains only qualitative facts, not
    scores, confidence values, priorities, or decisions. It avoids
    duplicating raw data already available on MessageContext,
    RetrievedContext, or ProcessedMedia.

    Attributes:
        sender_known: Whether the message identifies a sender.
        business_relationship_exists: Whether the receiving user has a
            recorded history with the related business.
        group_is_muted: Whether the related group is muted by the
            receiving user.
        has_media: Whether the message carries any processed media.
        historical_activity_level: A qualitative label ("none", "low",
            "moderate", "high") describing how much recent historical
            activity exists for the receiving user.
        similar_history_exists: Whether any historical messages
            sharing structured context with this message were
            retrieved.
    """

    sender_known: bool
    business_relationship_exists: bool
    group_is_muted: bool
    has_media: bool
    historical_activity_level: str
    similar_history_exists: bool


@dataclass
class ReasoningResult:
    """
    Complete reasoning output for a single message.

    Attributes:
        signals: The full list of explainable reasoning signals.
        summary: The high-level, interpreted summary of those signals.
    """

    signals: list[ReasoningSignal] = field(default_factory=list)
    summary: ReasoningSummary | None = None


class Reasoner:
    """
    Interprets assembled context, retrieved evidence, and processed
    media into structured, explainable reasoning signals.

    This class performs pure, deterministic interpretation. It does
    not access the Dataset, perform lookups, retrieve history, process
    media, or make any classification, scoring, or decision. It
    consumes only the public fields exposed by MessageContext,
    RetrievedContext, and ProcessedMedia, keeping it independent of
    the underlying Dataset schema.
    """

    #: Deterministic count thresholds used to label historical
    #: activity level. Boundaries are inclusive lower bounds, checked
    #: in descending order. The final entry (0, "none") guarantees a
    #: match for any non-negative count.
    HISTORY_ACTIVITY_THRESHOLDS: tuple[tuple[int, str], ...] = (
        (6, "high"),
        (3, "moderate"),
        (1, "low"),
        (0, "none"),
    )

    def reason(
        self,
        context: MessageContext,
        retrieved: RetrievedContext,
        media: ProcessedMedia,
    ) -> ReasoningResult:
        """
        Produce reasoning signals and a summary for a single message.

        Args:
            context: The MessageContext produced by ContextBuilder.
            retrieved: The RetrievedContext produced by Retriever.
            media: The ProcessedMedia produced by MediaProcessor.

        Returns:
            ReasoningResult: The full list of reasoning signals and
                their high-level summary.
        """
        signals: list[ReasoningSignal] = [
            *self._reason_sender(context),
            *self._reason_business(context),
            *self._reason_group(context, retrieved),
            *self._reason_history(retrieved),
            *self._reason_media(media),
        ]

        summary = self._build_summary(signals)

        return ReasoningResult(signals=signals, summary=summary)

    def _reason_sender(self, context: MessageContext) -> list[ReasoningSignal]:
        """
        Interpret facts about the message's sender identification.

        Args:
            context: The MessageContext to interpret.

        Returns:
            list[ReasoningSignal]: Signals describing sender
                identification.
        """
        sender_id = context.message.get("sender_user_id")
        sender_known = self._has_value(sender_id)

        if sender_known:
            explanation = f"A sender_user_id ({sender_id!r}) is present on the incoming message."
        else:
            explanation = "No sender_user_id is present on the incoming message."

        return [
            ReasoningSignal(
                name="sender_identified",
                value=sender_known,
                source=MESSAGE_CONTEXT_SOURCE,
                explanation=explanation,
            )
        ]

    def _reason_business(self, context: MessageContext) -> list[ReasoningSignal]:
        """
        Interpret facts about the message's related business account
        and the receiving user's history with it.

        Args:
            context: The MessageContext to interpret.

        Returns:
            list[ReasoningSignal]: Signals describing the business
                relationship.
        """
        signals: list[ReasoningSignal] = []

        is_business_conversation = bool(context.metadata.get("is_business"))
        signals.append(
            ReasoningSignal(
                name="is_business_conversation",
                value=is_business_conversation,
                source=MESSAGE_CONTEXT_SOURCE,
                explanation=(
                    "The message's conversation type is 'business'."
                    if is_business_conversation
                    else "The message's conversation type is not 'business'."
                ),
            )
        )

        relationship_exists = context.user_business is not None
        signals.append(
            ReasoningSignal(
                name="business_relationship_exists",
                value=relationship_exists,
                source=MESSAGE_CONTEXT_SOURCE,
                explanation=(
                    "A recorded history exists between the receiving "
                    "user and this business."
                    if relationship_exists
                    else "No recorded history exists between the "
                    "receiving user and this business."
                ),
            )
        )

        return signals

    def _reason_group(
        self, context: MessageContext, retrieved: RetrievedContext
    ) -> list[ReasoningSignal]:
        """
        Interpret facts about the message's related group, its
        membership, and its mute status.

        Args:
            context: The MessageContext to interpret.
            retrieved: The RetrievedContext holding the receiving
                user's behaviour profile.

        Returns:
            list[ReasoningSignal]: Signals describing the group
                relationship.
        """
        signals: list[ReasoningSignal] = []

        is_group_conversation = bool(context.metadata.get("is_group"))
        signals.append(
            ReasoningSignal(
                name="is_group_conversation",
                value=is_group_conversation,
                source=MESSAGE_CONTEXT_SOURCE,
                explanation=(
                    "The message's conversation type is 'group'."
                    if is_group_conversation
                    else "The message's conversation type is not 'group'."
                ),
            )
        )

        member_known = context.group_membership is not None
        signals.append(
            ReasoningSignal(
                name="group_membership_known",
                value=member_known,
                source=MESSAGE_CONTEXT_SOURCE,
                explanation=(
                    "The receiving user's membership record for this "
                    "group was resolved."
                    if member_known
                    else "No membership record was resolved for this "
                    "group."
                ),
            )
        )

        group_id = context.message.get("group_id")
        muted_groups = retrieved.behavior.muted_groups
        group_is_muted = self._has_value(group_id) and group_id in muted_groups

        signals.append(
            ReasoningSignal(
                name="group_is_muted",
                value=group_is_muted,
                source=RETRIEVED_CONTEXT_SOURCE,
                explanation=(
                    f"Group {group_id!r} appears in the receiving "
                    f"user's muted_groups list."
                    if group_is_muted
                    else "This group does not appear in the receiving "
                    "user's muted_groups list."
                ),
            )
        )

        return signals

    def _reason_history(self, retrieved: RetrievedContext) -> list[ReasoningSignal]:
        """
        Interpret facts about the receiving user's historical
        activity and the existence of similar historical messages.

        Args:
            retrieved: The RetrievedContext holding evidence and
                behaviour statistics.

        Returns:
            list[ReasoningSignal]: Signals describing historical
                activity.
        """
        signals: list[ReasoningSignal] = []

        recent_count = len(retrieved.evidence.recent_messages)
        activity_level = self._classify_activity_level(recent_count)

        signals.append(
            ReasoningSignal(
                name="historical_activity_level",
                value=activity_level,
                source=RETRIEVED_CONTEXT_SOURCE,
                explanation=(
                    f"{recent_count} recent historical message(s) were "
                    f"retrieved for the receiving user, classified as "
                    f"'{activity_level}' activity."
                ),
            )
        )

        similar_count = len(retrieved.evidence.similar_messages)
        similar_history_exists = similar_count > 0

        signals.append(
            ReasoningSignal(
                name="similar_history_exists",
                value=similar_history_exists,
                source=RETRIEVED_CONTEXT_SOURCE,
                explanation=(
                    f"{similar_count} historical message(s) sharing "
                    f"structured context with this message were "
                    f"retrieved."
                    if similar_history_exists
                    else "No historical messages sharing structured "
                    "context with this message were retrieved."
                ),
            )
        )

        engagement_observed = (
            retrieved.behavior.open_rate > 0.0
            or retrieved.behavior.reply_rate > 0.0
        )
        signals.append(
            ReasoningSignal(
                name="prior_engagement_observed",
                value=engagement_observed,
                source=RETRIEVED_CONTEXT_SOURCE,
                explanation=(
                    f"The receiving user's behaviour profile shows a "
                    f"non-zero open_rate ({retrieved.behavior.open_rate}) "
                    f"or reply_rate ({retrieved.behavior.reply_rate})."
                    if engagement_observed
                    else "The receiving user's behaviour profile shows "
                    "no recorded opens or replies."
                ),
            )
        )

        return signals

    def _reason_media(self, media: ProcessedMedia) -> list[ReasoningSignal]:
        """
        Interpret facts about the message's processed media.

        Args:
            media: The ProcessedMedia to interpret.

        Returns:
            list[ReasoningSignal]: Signals describing media presence
                and type.
        """
        summary = media.summary

        media_present = ReasoningSignal(
            name="has_media",
            value=summary.has_media,
            source=PROCESSED_MEDIA_SOURCE,
            explanation=(
                f"The message carries {summary.media_count} media "
                f"item(s) of type '{summary.media_type}'."
                if summary.has_media
                else "The message carries no media."
            ),
        )

        return [media_present]

    def _build_summary(self, signals: list[ReasoningSignal]) -> ReasoningSummary:
        """
        Distill the full list of reasoning signals into a high-level
        summary.

        Args:
            signals: The complete list of reasoning signals produced
                for this message.

        Returns:
            ReasoningSummary: The high-level, interpreted summary.
        """
        return ReasoningSummary(
            sender_known=bool(
                self._get_signal_value(signals, "sender_identified", False)
            ),
            business_relationship_exists=bool(
                self._get_signal_value(
                    signals, "business_relationship_exists", False
                )
            ),
            group_is_muted=bool(
                self._get_signal_value(signals, "group_is_muted", False)
            ),
            has_media=bool(self._get_signal_value(signals, "has_media", False)),
            historical_activity_level=str(
                self._get_signal_value(
                    signals, "historical_activity_level", "none"
                )
            ),
            similar_history_exists=bool(
                self._get_signal_value(signals, "similar_history_exists", False)
            ),
        )

    @staticmethod
    def _get_signal_value(
        signals: list[ReasoningSignal], name: str, default: SignalValue
    ) -> SignalValue:
        """
        Find the value of the first signal matching a given name.

        Args:
            signals: The signals to search.
            name: The signal name to look for.
            default: The value to return if no matching signal is
                found.

        Returns:
            SignalValue: The matching signal's value, or default.
        """
        for signal in signals:
            if signal.name == name:
                return signal.value

        return default

    def _classify_activity_level(self, recent_count: int) -> str:
        """
        Classify a recent-message count into a qualitative activity
        label using fixed, deterministic thresholds.

        Args:
            recent_count: The number of recent historical messages
                retrieved for the receiving user.

        Returns:
            str: One of "none", "low", "moderate", or "high".

        Raises:
            RuntimeError: If recent_count is negative and therefore
                cannot be classified by any configured threshold.
        """
        for threshold, label in self.HISTORY_ACTIVITY_THRESHOLDS:
            if recent_count >= threshold:
                return label

        raise RuntimeError(
            f"Unable to classify activity level for recent_count={recent_count}."
        )

    @staticmethod
    def _has_value(value: Any) -> bool:
        """
        Determine whether a raw value should be treated as present
        (i.e. not None or an empty/whitespace-only string).

        Args:
            value: The raw value to check.

        Returns:
            bool: True if the value is present, False otherwise.
        """
        if value is None:
            return False

        if isinstance(value, str) and value.strip() == "":
            return False

        return True