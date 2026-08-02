"""
output_formatter.py
====================

Presentation layer for the WhatsApp Notification Prioritization System.

Responsibility
--------------
This module converts the already-computed outputs of the upstream pipeline
stages (context_builder, retriever, media_processor, reasoner, scorer,
decision_engine) into a single, presentation-ready ``FormattedOutput``
object.

This module is strictly a formatting layer. It performs no reasoning,
scoring, retrieval, media processing, lookups, or decision-making of any
kind. It never mutates or duplicates the internal state of upstream
objects; it only reads their existing public fields and produces new,
independent string and primitive values.

Upstream contract
------------------
This module is written against the following actual public shapes of the
upstream dataclasses, as exposed by the current project:

    MessageContext.message: Mapping[str, Any]
        The raw message payload. The message identifier is read via
        ``message_context.message.get("message_id")``.

    RetrievedContext.evidence: RetrievalEvidence
        Structured evidence with the fields ``recent_messages``,
        ``similar_messages``, ``business_messages``, and
        ``group_messages``.
    RetrievedContext.evidence_message_ids: Collection[str]
        The identifiers of every retrieved evidence message. Used to
        derive the evidence count without inspecting the internal
        structure of ``RetrievalEvidence``.

    ProcessedMedia.summary: MediaSummary
        Structured media information with the fields ``has_media``,
        ``media_type``, ``media_count``, and ``total_size_bytes``.

    ReasoningResult.summary: ReasoningSummary
        Structured reasoning information with the fields
        ``sender_known``, ``business_relationship_exists``,
        ``group_is_muted``, ``has_media``, ``historical_activity_level``,
        and ``similar_history_exists``.

    ScoringResult.normalized_score: float
        The 0-100 normalized score produced by the scorer.

    DecisionResult.decision: Decision
        The final routing decision enum value.
    DecisionResult.summary: DecisionSummary | None
        Structured decision information with the fields
        ``override_applied`` and ``rule_name``. If ``None``, this module
        treats it defensively as ``override_applied=False`` and
        ``rule_name=None`` rather than raising an exception.

Design notes
------------
- All output values are plain, independent Python primitives (str, float,
  int) or the shared ``Decision`` enum. No references to upstream mutable
  state are retained on ``FormattedOutput``.
- The textual report is built from small, single-purpose helper methods so
  that each piece of formatted text can be tested in isolation.
- No I/O, printing, or logging is performed anywhere in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from context_builder import MessageContext
from decision_engine import Decision, DecisionResult
from media_processor import ProcessedMedia
from reasoner import ReasoningResult
from retriever import RetrievedContext
from scorer import ScoringResult

# ----------------------------------------------------------------------
# Report layout constants.
#
# Centralising every label here avoids magic strings and duplicated
# literals inside the helper methods that assemble the textual report.
# ----------------------------------------------------------------------
_REPORT_DIVIDER: Final[str] = "-" * 48
_LABEL_MESSAGE_ID: Final[str] = "Message ID"
_LABEL_DECISION: Final[str] = "Decision"
_LABEL_NORMALIZED_SCORE: Final[str] = "Normalized Score"
_LABEL_REASONING_SUMMARY: Final[str] = "Reasoning Summary"
_LABEL_EVIDENCE_COUNT: Final[str] = "Evidence Messages Retrieved"
_LABEL_MEDIA_ATTACHED: Final[str] = "Media Attached"
_LABEL_MEDIA_TYPE: Final[str] = "Media Type"
_LABEL_MEDIA_COUNT: Final[str] = "Media Count"
_LABEL_MEDIA_TOTAL_SIZE: Final[str] = "Media Total Size (bytes)"
_LABEL_OVERRIDE_APPLIED: Final[str] = "Override Applied"
_LABEL_APPLIED_RULE: Final[str] = "Applied Rule"

_LABEL_SENDER_IDENTIFIED: Final[str] = "Sender identified"
_LABEL_BUSINESS_RELATIONSHIP: Final[str] = "Business relationship"
_LABEL_MUTED_GROUP: Final[str] = "Muted group"
_LABEL_HISTORICAL_ACTIVITY: Final[str] = "Historical activity"
_LABEL_SIMILAR_HISTORY: Final[str] = "Similar history"
_LABEL_MEDIA_ATTACHED_SIGNAL: Final[str] = "Media attached"

_VALUE_UNKNOWN: Final[str] = "Unknown"
_VALUE_NONE: Final[str] = "None"
_VALUE_YES: Final[str] = "Yes"
_VALUE_NO: Final[str] = "No"

_SCORE_DECIMAL_PLACES: Final[int] = 2

_DECISION_SUMMARY_TEMPLATE: Final[str] = (
    "Routing decision '{decision}' was reached with a normalized score of "
    "{score:.{places}f}."
)
_DECISION_SUMMARY_OVERRIDE_SUFFIX: Final[str] = " An override rule was applied: {rule}."

_REASONING_SUMMARY_LINE_SEPARATOR: Final[str] = "\n"
_VALUE_NO_REASONING_SUMMARY: Final[str] = "No reasoning summary available."

_REPORT_INDENT: Final[str] = "  "


@dataclass(frozen=True)
class FormattedOutput:
    """
    Presentation-ready representation of a single routed message.

    This dataclass intentionally holds only primitive, independent values.
    It never stores references to upstream objects, so callers cannot
    accidentally mutate pipeline state through it.

    Attributes:
        message_id: Identifier of the message this output describes.
        decision: Final routing decision chosen by the decision engine.
        normalized_score: The 0-100 normalized score produced by the scorer.
        reasoning_summary: Human-readable summary built from
            ``ReasoningSummary`` fields.
        decision_summary: Human-readable one-line explanation of the
            routing decision, including override information if relevant.
        evidence_message_count: Number of historical evidence messages that
            were retrieved and considered for this message.
        formatted_report: Complete multi-line, presentation-ready report
            suitable for logging, debugging, or console output.
    """

    message_id: str
    decision: Decision
    normalized_score: float
    reasoning_summary: str
    decision_summary: str
    evidence_message_count: int
    formatted_report: str


class OutputFormatter:
    """
    Formats the outputs of the upstream pipeline stages into a
    ``FormattedOutput`` instance.

    This class has exactly one public method, ``format``. All other
    methods are private helpers, each responsible for producing a single
    piece of the final formatted output. No helper method performs
    reasoning, scoring, retrieval, or decision-making; each one only reads
    already-computed values and renders them as text or primitives.
    """

    def format(
        self,
        message_context: MessageContext,
        retrieved_context: RetrievedContext,
        processed_media: ProcessedMedia,
        reasoning_result: ReasoningResult,
        scoring_result: ScoringResult,
        decision_result: DecisionResult,
    ) -> FormattedOutput:
        """
        Build a presentation-ready ``FormattedOutput`` from the outputs of
        every upstream pipeline stage.

        Args:
            message_context: Read-only context for the message being
                formatted, produced by ``context_builder``.
            retrieved_context: Read-only historical evidence and behaviour
                statistics, produced by ``retriever``.
            processed_media: Read-only normalized media metadata for the
                message, produced by ``media_processor``.
            reasoning_result: Read-only reasoning signals and summary,
                produced by ``reasoner``.
            scoring_result: Read-only normalized score, produced by
                ``scorer``.
            decision_result: Read-only routing decision, produced by
                ``decision_engine``.

        Returns:
            A ``FormattedOutput`` instance containing only presentation
            -ready primitive values, independent of all upstream objects.
        """
        message_id = self._extract_message_id(message_context)
        evidence_message_count = self._count_evidence(retrieved_context)
        reasoning_summary = self._build_reasoning_summary(reasoning_result)
        decision_summary = self._build_decision_summary(scoring_result, decision_result)

        formatted_report = self._build_report(
            message_id=message_id,
            decision_result=decision_result,
            scoring_result=scoring_result,
            reasoning_summary=reasoning_summary,
            evidence_message_count=evidence_message_count,
            processed_media=processed_media,
        )

        return FormattedOutput(
            message_id=message_id,
            decision=decision_result.decision,
            normalized_score=scoring_result.normalized_score,
            reasoning_summary=reasoning_summary,
            decision_summary=decision_summary,
            evidence_message_count=evidence_message_count,
            formatted_report=formatted_report,
        )

    def _extract_message_id(self, message_context: MessageContext) -> str:
        """
        Read the message identifier from the raw message payload.

        Args:
            message_context: Read-only context for the message being
                formatted.

        Returns:
            The message identifier as a string, or the literal string
            ``"Unknown"`` if it is ``None`` or an empty string in the
            message payload. The return value is always ``str``,
            regardless of the underlying type stored in the message
            payload (for example ``int`` or ``uuid.UUID``). Valid falsy
            identifiers, such as ``0``, are preserved rather than treated
            as missing.
        """
        message_id = message_context.message.get("message_id")
        return str(message_id) if message_id not in (None, "") else _VALUE_UNKNOWN

    def _count_evidence(self, retrieved_context: RetrievedContext) -> int:
        """
        Count how many historical evidence messages were retrieved.

        The count is derived from ``evidence_message_ids`` rather than
        from the internal structure of ``RetrievalEvidence``, since the
        identifier collection is the authoritative, deduplicated record of
        every retrieved evidence message.

        Args:
            retrieved_context: Read-only retrieval result for the message
                being formatted.

        Returns:
            The number of evidence messages retrieved.
        """
        return len(retrieved_context.evidence_message_ids)

    def _build_reasoning_summary_lines(self, reasoning_result: ReasoningResult) -> list[str]:
        """
        Render the structured ``ReasoningSummary`` fields into individual
        report lines.

        Args:
            reasoning_result: Read-only reasoning output for the message
                being formatted.

        Returns:
            A list of formatted lines describing each ``ReasoningSummary``
            field, or an empty list if no reasoning summary is available.
        """
        summary = reasoning_result.summary

        if summary is None:
            return []

        return [
            f"{_LABEL_SENDER_IDENTIFIED}: {self._format_bool(summary.sender_known)}",
            f"{_LABEL_BUSINESS_RELATIONSHIP}: "
            f"{self._format_bool(summary.business_relationship_exists)}",
            f"{_LABEL_MUTED_GROUP}: {self._format_bool(summary.group_is_muted)}",
            f"{_LABEL_HISTORICAL_ACTIVITY}: {summary.historical_activity_level}",
            f"{_LABEL_SIMILAR_HISTORY}: {self._format_bool(summary.similar_history_exists)}",
            f"{_LABEL_MEDIA_ATTACHED_SIGNAL}: {self._format_bool(summary.has_media)}",
        ]

    def _build_reasoning_summary(self, reasoning_result: ReasoningResult) -> str:
        """
        Render the structured ``ReasoningSummary`` fields into a readable,
        multi-line summary block.

        Args:
            reasoning_result: Read-only reasoning output for the message
                being formatted.

        Returns:
            A human-readable, multi-line reasoning summary string, or the
            literal string ``"No reasoning summary available."`` if
            ``reasoning_result.summary`` is ``None``.
        """
        lines = self._build_reasoning_summary_lines(reasoning_result)

        if not lines:
            return _VALUE_NO_REASONING_SUMMARY

        return _REASONING_SUMMARY_LINE_SEPARATOR.join(lines)

    def _resolve_decision_summary(self, decision_result: DecisionResult) -> tuple[bool, str | None]:
        """
        Read ``override_applied`` and ``rule_name`` from the decision
        result's summary, defensively falling back to safe defaults if the
        summary itself is missing.

        Args:
            decision_result: Read-only decision output for the message
                being formatted.

        Returns:
            A tuple of ``(override_applied, rule_name)``. If
            ``decision_result.summary`` is ``None``, this is always
            ``(False, None)``.
        """
        decision_summary = decision_result.summary

        if decision_summary is None:
            return False, None

        return decision_summary.override_applied, decision_summary.rule_name

    def _build_decision_summary(
        self,
        scoring_result: ScoringResult,
        decision_result: DecisionResult,
    ) -> str:
        """
        Build a one-line human-readable explanation of the routing
        decision, including override information when applicable.

        Args:
            scoring_result: Read-only scoring output for the message being
                formatted.
            decision_result: Read-only decision output for the message
                being formatted.

        Returns:
            A single-line decision summary string.
        """
        override_applied, rule_name = self._resolve_decision_summary(decision_result)

        summary = _DECISION_SUMMARY_TEMPLATE.format(
            decision=decision_result.decision.value,
            score=scoring_result.normalized_score,
            places=_SCORE_DECIMAL_PLACES,
        )

        if override_applied and rule_name:
            summary += _DECISION_SUMMARY_OVERRIDE_SUFFIX.format(rule=rule_name)

        return summary

    def _format_bool(self, value: bool) -> str:
        """
        Render a boolean value as a human-readable ``"Yes"`` or ``"No"``.

        Args:
            value: The boolean value to render.

        Returns:
            ``"Yes"`` if ``value`` is truthy, otherwise ``"No"``.
        """
        return _VALUE_YES if value else _VALUE_NO

    def _format_score(self, normalized_score: float) -> str:
        """
        Render the normalized score with a fixed number of decimal places.

        Args:
            normalized_score: The 0-100 normalized score to render.

        Returns:
            The score formatted as a fixed-precision string.
        """
        return f"{float(normalized_score):.{_SCORE_DECIMAL_PLACES}f}"

    def _format_applied_rule(self, rule_name: str | None) -> str:
        """
        Render the applied override rule name, or a placeholder if none
        was applied.

        Args:
            rule_name: Name of the override rule that was applied, or
                ``None`` if no override was applied.

        Returns:
            The rule name, or the literal string ``"None"`` if absent.
        """
        return rule_name if rule_name else _VALUE_NONE

    def _build_media_report_lines(self, processed_media: ProcessedMedia) -> list[str]:
        """
        Render the structured ``MediaSummary`` fields into report lines.

        Args:
            processed_media: Read-only normalized media metadata for the
                message being formatted.

        Returns:
            A list of formatted report lines describing the media
            attached to the message, if any.
        """
        media_summary = processed_media.summary

        lines = [
            f"{_LABEL_MEDIA_ATTACHED}: {self._format_bool(media_summary.has_media)}",
        ]

        if media_summary.has_media:
            lines.append(f"{_LABEL_MEDIA_TYPE}: {media_summary.media_type}")
            lines.append(f"{_LABEL_MEDIA_COUNT}: {media_summary.media_count}")
            lines.append(f"{_LABEL_MEDIA_TOTAL_SIZE}: {media_summary.total_size_bytes}")

        return lines

    def _indent_lines(self, block: str) -> list[str]:
        """
        Split a multi-line text block into individually indented lines,
        for nesting underneath a report section header.

        Args:
            block: The multi-line text block to indent.

        Returns:
            A list of indented lines, one per line of ``block``.
        """
        return [f"{_REPORT_INDENT}{line}" for line in block.split(_REASONING_SUMMARY_LINE_SEPARATOR)]

    def _build_report(
        self,
        message_id: str,
        decision_result: DecisionResult,
        scoring_result: ScoringResult,
        reasoning_summary: str,
        evidence_message_count: int,
        processed_media: ProcessedMedia,
    ) -> str:
        """
        Assemble the complete multi-line, presentation-ready report.

        Args:
            message_id: Identifier of the message being formatted.
            decision_result: Read-only decision output for the message
                being formatted.
            scoring_result: Read-only scoring output for the message being
                formatted.
            reasoning_summary: Human-readable summary built from
                ``ReasoningSummary``, for the message being formatted.
            evidence_message_count: Number of historical evidence messages
                retrieved for the message being formatted.
            processed_media: Read-only normalized media metadata for the
                message being formatted.

        Returns:
            A clean, multi-line report string with no colors, emojis,
            timestamps, or console formatting, suitable for logging,
            debugging, or console output.
        """
        override_applied, rule_name = self._resolve_decision_summary(decision_result)

        lines = [
            _REPORT_DIVIDER,
            f"{_LABEL_MESSAGE_ID}: {message_id}",
            f"{_LABEL_DECISION}: {decision_result.decision.value}",
            f"{_LABEL_NORMALIZED_SCORE}: {self._format_score(scoring_result.normalized_score)}",
            f"{_LABEL_REASONING_SUMMARY}:",
            *self._indent_lines(reasoning_summary),
            f"{_LABEL_EVIDENCE_COUNT}: {evidence_message_count}",
        ]

        lines.extend(self._build_media_report_lines(processed_media))

        lines.append(f"{_LABEL_OVERRIDE_APPLIED}: {self._format_bool(override_applied)}")
        lines.append(f"{_LABEL_APPLIED_RULE}: {self._format_applied_rule(rule_name)}")
        lines.append(_REPORT_DIVIDER)

        return "\n".join(lines)