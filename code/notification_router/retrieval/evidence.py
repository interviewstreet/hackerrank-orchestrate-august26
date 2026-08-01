"""Evidence ranking, filtering, and ownership validation."""

from __future__ import annotations

from dataclasses import dataclass

from notification_router.data.indexes import DatasetIndexes, MessageContext
from notification_router.retrieval.retriever import RetrievalResult


@dataclass(frozen=True, slots=True)
class EvidenceSelection:
    """Validated evidence selected from ranked retrieval candidates."""

    message_ids: tuple[str, ...]
    results: tuple[RetrievalResult, ...]

    @property
    def serialized(self) -> str:
        return ";".join(self.message_ids) or "none"


class EvidenceSelector:
    """Keep only useful, same-user, valid historical evidence."""

    def __init__(
        self,
        indexes: DatasetIndexes,
        *,
        limit: int = 3,
        trailing_score_floor: float = 0.29,
        trailing_relative_floor: float = 0.65,
    ) -> None:
        self.indexes = indexes
        self.limit = limit
        self.trailing_score_floor = trailing_score_floor
        self.trailing_relative_floor = trailing_relative_floor

    def _is_relevant(
        self,
        result: RetrievalResult,
        *,
        has_text: bool,
        selected_count: int,
        top_score: float,
    ) -> bool:
        semantic_or_entity_match = (
            result.exact_entity or (has_text and result.text_similarity >= 0.08)
        )
        if not semantic_or_entity_match:
            return False
        if selected_count == 0:
            return True
        return (
            result.score >= self.trailing_score_floor
            or result.score >= top_score * self.trailing_relative_floor
        )

    def validate_message_ids(
        self, context: MessageContext, message_ids: tuple[str, ...]
    ) -> bool:
        """Check count, uniqueness, existence, and receiving-user ownership."""
        if len(message_ids) > self.limit or len(message_ids) != len(set(message_ids)):
            return False
        user_id = context.message["user_id"]
        return all(
            message_id in self.indexes.historical_messages
            and self.indexes.historical_messages[message_id]["user_id"] == user_id
            for message_id in message_ids
        )

    def select(
        self,
        context: MessageContext,
        ranked: tuple[RetrievalResult, ...],
        *,
        augmented_text: str = "",
    ) -> EvidenceSelection:
        """Validate ownership, relevance, uniqueness, and output count."""
        user_id = context.message["user_id"]
        has_text = bool(str(context.message["message_text"]).strip() or augmented_text.strip())
        selected: list[RetrievalResult] = []
        seen: set[str] = set()
        top_score = ranked[0].score if ranked else 0.0
        for result in ranked:
            if len(selected) >= self.limit:
                break
            if result.message_id in seen or not self._is_relevant(
                result,
                has_text=has_text,
                selected_count=len(selected),
                top_score=top_score,
            ):
                continue
            history = self.indexes.historical_messages.get(result.message_id)
            if history is None or history["user_id"] != user_id:
                continue
            seen.add(result.message_id)
            selected.append(result)
        selection = EvidenceSelection(
            message_ids=tuple(result.message_id for result in selected),
            results=tuple(selected),
        )
        if not self.validate_message_ids(context, selection.message_ids):
            raise ValueError("Evidence selection failed ownership or integrity validation")
        return selection
