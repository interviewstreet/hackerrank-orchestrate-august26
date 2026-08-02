"""
retriever.py

Responsible ONLY for retrieving historical evidence relevant to a
single incoming message, and for summarizing descriptive statistics
of the receiving user's past behaviour.

This module performs deterministic, rule-based lookups and filters
over the Dataset's historical tables (message_history.csv,
message_events.csv, group_members.csv). It does NOT classify
messages, predict notify/digest/mute outcomes, compute
confidence/urgency/priority, perform reasoning, call Gemini, perform
OCR/speech recognition, process media, or use embeddings / FAISS /
vector search of any kind.

Given a MessageContext (produced by context_builder.py) and the
Dataset (produced by loader.py), Retriever returns a RetrievedContext
containing structured evidence and a behaviour profile.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from context_builder import MessageContext
from loader import Dataset

#: Type alias for a single record represented as a plain dictionary.
Record = dict[str, Any]


@dataclass
class BehaviorProfile:
    """
    Descriptive statistics summarizing the receiving user's historical
    interaction behaviour. Purely descriptive — no interpretation,
    scoring, or classification is performed.

    Attributes:
        open_rate: Fraction of historical message_events rows where
            message_opened is True.
        reply_rate: Fraction of historical message_events rows where
            message_replied is True.
        dismiss_rate: Fraction of historical message_events rows where
            notification_dismissed is True.
        report_rate: Fraction of historical message_events rows where
            message_reported is True.
        average_reaction_time_minutes: Mean of reaction_time_minutes
            across historical message_events rows with a recorded
            value. 0.0 if no values are available.
        muted_groups: group_ids where group_muted_by_user is True in
            group_members.csv.
    """

    open_rate: float
    reply_rate: float
    dismiss_rate: float
    report_rate: float
    average_reaction_time_minutes: float
    muted_groups: list[str] = field(default_factory=list)


@dataclass
class RetrievalEvidence:
    """
    Historical messages retrieved as evidence for the current message.

    Attributes:
        recent_messages: Recent historical messages for the receiving
            user, sorted by created_at descending.
        similar_messages: Historical messages sharing structured
            context (sender, business, or group) with the current
            message, sorted by created_at descending.
        business_messages: Historical messages involving the same
            business, sorted by created_at descending.
        group_messages: Historical messages involving the same group,
            sorted by created_at descending.
    """

    recent_messages: list[Record] = field(default_factory=list)
    similar_messages: list[Record] = field(default_factory=list)
    business_messages: list[Record] = field(default_factory=list)
    group_messages: list[Record] = field(default_factory=list)


@dataclass
class RetrievedContext:
    """
    Complete retrieval output for a single message.

    Attributes:
        evidence: The retrieved historical evidence.
        behavior: The receiving user's behaviour profile.
        evidence_message_ids: Unique, deterministically-ordered
            message_ids drawn from every retrieved evidence message.
    """

    evidence: RetrievalEvidence
    behavior: BehaviorProfile
    evidence_message_ids: list[str] = field(default_factory=list)


class Retriever:
    """
    Retrieves historical evidence and behavioural statistics relevant
    to a single incoming message.

    This class performs deterministic, rule-based filtering over the
    Dataset's historical tables. It does not mutate the Dataset or any
    DataFrame, and it does not perform reasoning, classification, or
    similarity search via embeddings/vector databases.
    """

    #: Default maximum number of rows returned per evidence category.
    #: Shared across all retrieval methods so downstream modules
    #: (Reasoner, MediaProcessor, Safety) can reuse the same default.
    DEFAULT_HISTORY_LIMIT: int = 10

    #: Columns required on the message inside MessageContext.
    REQUIRED_MESSAGE_COLUMNS: tuple[str, ...] = ("message_id", "user_id")

    #: Structured fields used to determine message similarity.
    #: conversation_type is intentionally excluded: it is too coarse
    #: (nearly every message shares a business or group) and would
    #: flood similarity results.
    SIMILARITY_COLUMNS: tuple[str, ...] = (
        "sender_user_id",
        "business_id",
        "group_id",
    )

    def __init__(self, dataset: Dataset) -> None:
        """
        Initialize the Retriever.

        Args:
            dataset: The Dataset object returned by loader.py.
        """
        self._dataset = dataset

    def retrieve(self, context: MessageContext) -> RetrievedContext:
        """
        Retrieve historical evidence and behaviour statistics for the
        given message context.

        Args:
            context: The MessageContext produced by ContextBuilder.

        Returns:
            RetrievedContext: The assembled evidence and behaviour
                profile.

        Raises:
            ValueError: If the message inside context is missing
                required fields.
        """
        self._validate_context(context)

        evidence = RetrievalEvidence(
            recent_messages=self.retrieve_recent_messages(context),
            similar_messages=self.retrieve_similar_messages(context),
            business_messages=self.retrieve_business_messages(context),
            group_messages=self.retrieve_group_messages(context),
        )
        behavior = self.summarize_behavior(context)
        evidence_ids = self.collect_evidence_ids(evidence)

        return RetrievedContext(
            evidence=evidence,
            behavior=behavior,
            evidence_message_ids=evidence_ids,
        )

    def _validate_context(self, context: MessageContext) -> None:
        """
        Ensure the message inside context contains required fields.

        Args:
            context: The MessageContext to validate.

        Raises:
            ValueError: If any required field is missing.
        """
        missing = [
            column for column in self.REQUIRED_MESSAGE_COLUMNS
            if column not in context.message
        ]

        if missing:
            raise ValueError(
                f"MessageContext.message is missing required field(s): "
                f"{', '.join(missing)}"
            )

    # ------------------------------------------------------------------
    # Evidence retrieval
    # ------------------------------------------------------------------

    def retrieve_recent_messages(self, context: MessageContext) -> list[Record]:
        """
        Retrieve the receiving user's most recent historical messages.

        Args:
            context: The current message context.

        Returns:
            list[dict]: Recent historical messages, sorted by
                created_at descending.
        """
        history = self._dataset.message_history
        user_id = context.message.get("user_id")
        message_id = context.message.get("message_id")

        if not self._has_value(user_id) or not self._has_column(history, "user_id"):
            return []

        mask = history["user_id"] == user_id
        mask &= self._exclude_current_message_mask(history, message_id)

        return self._sort_and_limit(history.loc[mask], self.DEFAULT_HISTORY_LIMIT)

    def retrieve_similar_messages(self, context: MessageContext) -> list[Record]:
        """
        Retrieve historical messages sharing structured context with
        the current message: same sender, same business, or same
        group. Retrieval is fully deterministic (no embeddings, no
        vector search, no text overlap ranking) and sorted by
        created_at descending.

        Args:
            context: The current message context.

        Returns:
            list[dict]: Similar historical messages, sorted by
                created_at descending.
        """
        history = self._dataset.message_history
        message_id = context.message.get("message_id")

        exclude_mask = self._exclude_current_message_mask(history, message_id)
        match_mask = pd.Series(False, index=history.index)
        matched_any_condition = False

        for column in self.SIMILARITY_COLUMNS:
            value = context.message.get(column)

            if self._has_column(history, column) and self._has_value(value):
                match_mask |= history[column] == value
                matched_any_condition = True

        if not matched_any_condition:
            return []

        candidates = history.loc[exclude_mask & match_mask]

        return self._sort_and_limit(candidates, self.DEFAULT_HISTORY_LIMIT)

    def retrieve_business_messages(self, context: MessageContext) -> list[Record]:
        """
        Retrieve historical messages involving the same business as
        the current message.

        Args:
            context: The current message context.

        Returns:
            list[dict]: Historical messages for the same business,
                sorted by created_at descending.
        """
        history = self._dataset.message_history
        business_id = context.message.get("business_id")
        message_id = context.message.get("message_id")

        if not self._has_value(business_id) or not self._has_column(history, "business_id"):
            return []

        mask = history["business_id"] == business_id
        mask &= self._exclude_current_message_mask(history, message_id)

        return self._sort_and_limit(history.loc[mask], self.DEFAULT_HISTORY_LIMIT)

    def retrieve_group_messages(self, context: MessageContext) -> list[Record]:
        """
        Retrieve historical messages involving the same group as the
        current message.

        Args:
            context: The current message context.

        Returns:
            list[dict]: Historical messages for the same group, sorted
                by created_at descending.
        """
        history = self._dataset.message_history
        group_id = context.message.get("group_id")
        message_id = context.message.get("message_id")

        if not self._has_value(group_id) or not self._has_column(history, "group_id"):
            return []

        mask = history["group_id"] == group_id
        mask &= self._exclude_current_message_mask(history, message_id)

        return self._sort_and_limit(history.loc[mask], self.DEFAULT_HISTORY_LIMIT)

    # ------------------------------------------------------------------
    # Behaviour profile
    # ------------------------------------------------------------------

    def summarize_behavior(self, context: MessageContext) -> BehaviorProfile:
        """
        Summarize the receiving user's historical interaction
        behaviour as descriptive statistics only.

        Args:
            context: The current message context.

        Returns:
            BehaviorProfile: Descriptive interaction rates and muted
                groups.
        """
        user_id = context.message.get("user_id")

        open_rate, reply_rate, dismiss_rate, report_rate, avg_reaction = (
            self._compute_event_stats(user_id)
        )

        return BehaviorProfile(
            open_rate=open_rate,
            reply_rate=reply_rate,
            dismiss_rate=dismiss_rate,
            report_rate=report_rate,
            average_reaction_time_minutes=avg_reaction,
            muted_groups=self._collect_muted_groups(user_id),
        )

    def _compute_event_stats(
        self, user_id: Any
    ) -> tuple[float, float, float, float, float]:
        """
        Compute open/reply/dismiss/report rates and average reaction
        time from message_events.csv for the given user.

        Args:
            user_id: The receiving user's id.

        Returns:
            tuple[float, float, float, float, float]: open_rate,
                reply_rate, dismiss_rate, report_rate,
                average_reaction_time_minutes. All 0.0 if no event
                data is available.
        """
        events = self._dataset.message_events

        if not self._has_value(user_id) or not self._has_column(events, "user_id"):
            return 0.0, 0.0, 0.0, 0.0, 0.0

        user_events = events.loc[events["user_id"] == user_id]
        total = len(user_events)

        if total == 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0

        open_rate = self._boolean_rate(user_events, "message_opened", total)
        reply_rate = self._boolean_rate(user_events, "message_replied", total)
        dismiss_rate = self._boolean_rate(user_events, "notification_dismissed", total)
        report_rate = self._boolean_rate(user_events, "message_reported", total)
        avg_reaction = self._average_reaction_time(user_events)

        return open_rate, reply_rate, dismiss_rate, report_rate, avg_reaction

    def _boolean_rate(
        self, dataframe: pd.DataFrame, column: str, total: int
    ) -> float:
        """
        Compute the fraction of rows where a boolean-like column is
        truthy.

        Values are coerced numerically rather than via bool(), since
        boolean-like columns may be stored as native bools, 0/1
        integers, or string representations such as "0"/"1" (where
        bool("0") would incorrectly evaluate to True).

        Args:
            dataframe: The rows to evaluate.
            column: The boolean-like column name.
            total: The total row count (denominator).

        Returns:
            float: The rate, or 0.0 if the column does not exist or
                total is 0.
        """
        if not self._has_column(dataframe, column) or total == 0:
            return 0.0

        numeric_values = pd.to_numeric(dataframe[column], errors="coerce").fillna(0)

        return float(numeric_values.astype(bool).sum()) / total

    def _average_reaction_time(self, dataframe: pd.DataFrame) -> float:
        """
        Compute the mean reaction_time_minutes across rows with a
        recorded value.

        Args:
            dataframe: The rows to evaluate.

        Returns:
            float: The mean reaction time in minutes, or 0.0 if no
                values are available.
        """
        if not self._has_column(dataframe, "reaction_time_minutes"):
            return 0.0

        values = pd.to_numeric(
            dataframe["reaction_time_minutes"], errors="coerce"
        ).dropna()

        if values.empty:
            return 0.0

        return float(values.mean())

    def _collect_muted_groups(self, user_id: Any) -> list[str]:
        """
        Collect group_ids the user has muted, using
        group_muted_by_user in group_members.csv.

        Args:
            user_id: The receiving user's id.

        Returns:
            list[str]: Muted group_ids, deterministically ordered.
        """
        members = self._dataset.group_members

        required_columns = ("user_id", "group_id", "group_muted_by_user")
        if not self._has_value(user_id) or any(
            not self._has_column(members, column) for column in required_columns
        ):
            return []

        user_rows = members.loc[members["user_id"] == user_id]

        if user_rows.empty:
            return []

        muted_flags = pd.to_numeric(
            user_rows["group_muted_by_user"], errors="coerce"
        ).fillna(0).astype(bool)
        muted_rows = user_rows.loc[muted_flags]

        return self._unique_ordered_ids(muted_rows, "group_id")

    # ------------------------------------------------------------------
    # Evidence id collection
    # ------------------------------------------------------------------

    def collect_evidence_ids(self, evidence: RetrievalEvidence) -> list[str]:
        """
        Collect unique message_ids from every retrieved evidence
        message, preserving deterministic first-seen ordering.

        Args:
            evidence: The retrieved evidence.

        Returns:
            list[str]: Unique message_ids in first-seen order.
        """
        ordered_records: list[Record] = [
            *evidence.recent_messages,
            *evidence.similar_messages,
            *evidence.business_messages,
            *evidence.group_messages,
        ]

        seen: set[str] = set()
        evidence_ids: list[str] = []

        for record in ordered_records:
            message_id = record.get("message_id")

            if not self._has_value(message_id):
                continue

            message_id = str(message_id)

            if message_id not in seen:
                seen.add(message_id)
                evidence_ids.append(message_id)

        return evidence_ids

    # ------------------------------------------------------------------
    # Shared low-level helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _has_value(value: Any) -> bool:
        """
        Determine whether a raw value should be treated as present
        (i.e. not None/NaN/empty-string).

        Args:
            value: The raw value to check.

        Returns:
            bool: True if the value is present, False otherwise.
        """
        if value is None:
            return False

        if pd.isna(value):
            return False

        if isinstance(value, str) and value.strip() == "":
            return False

        return True

    @staticmethod
    def _has_column(dataframe: pd.DataFrame, column: str) -> bool:
        """Check whether a column exists on a DataFrame."""
        return column in dataframe.columns

    def _exclude_current_message_mask(
        self, dataframe: pd.DataFrame, message_id: Any
    ) -> pd.Series:
        """
        Build a boolean mask excluding the current message_id from a
        DataFrame, so a message never appears as its own evidence.

        Args:
            dataframe: The DataFrame to build the mask for.
            message_id: The current message's id.

        Returns:
            pd.Series: A boolean mask, True where the row should be
                kept.
        """
        if not self._has_column(dataframe, "message_id") or not self._has_value(message_id):
            return pd.Series(True, index=dataframe.index)

        return dataframe["message_id"] != message_id

    def _sort_and_limit(self, dataframe: pd.DataFrame, limit: int) -> list[Record]:
        """
        Sort a DataFrame by created_at descending (most recent first)
        when available, then limit and convert to records.

        created_at is parsed as datetime for sorting purposes only, so
        chronological order is correct regardless of the original
        string formatting; the original created_at values in the
        returned records are left untouched.

        Args:
            dataframe: The filtered DataFrame.
            limit: Maximum number of rows to return.

        Returns:
            list[dict]: The resulting records.
        """
        if dataframe.empty:
            return []

        if self._has_column(dataframe, "created_at"):
            sort_key = pd.to_datetime(dataframe["created_at"], errors="coerce")
            dataframe = dataframe.assign(_sort_key=sort_key).sort_values(
                "_sort_key", ascending=False, na_position="last"
            ).drop(columns=["_sort_key"])

        return self._to_records(dataframe.head(limit))

    @staticmethod
    def _unique_ordered_ids(dataframe: pd.DataFrame, id_column: str) -> list[str]:
        """
        Extract unique, deterministically-ordered string ids from a
        DataFrame column.

        Args:
            dataframe: The source DataFrame.
            id_column: The column holding ids to extract.

        Returns:
            list[str]: Unique ids in first-seen order.
        """
        seen: set[str] = set()
        ordered_ids: list[str] = []

        for raw_id in dataframe[id_column]:
            if pd.isna(raw_id):
                continue

            id_str = str(raw_id)

            if id_str not in seen:
                seen.add(id_str)
                ordered_ids.append(id_str)

        return ordered_ids

    @staticmethod
    def _to_records(dataframe: pd.DataFrame) -> list[Record]:
        """
        Convert a DataFrame into a list of plain dictionaries.

        Args:
            dataframe: The DataFrame to convert.

        Returns:
            list[dict]: One dictionary per row.
        """
        return dataframe.to_dict(orient="records")