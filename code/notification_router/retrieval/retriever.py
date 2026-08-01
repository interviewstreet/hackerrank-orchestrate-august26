"""Same-user hybrid lexical and metadata retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from notification_router.data.indexes import DatasetIndexes, MessageContext, Record
from notification_router.features.behavior import conversation_entity
from notification_router.features.text import normalize_text


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """One ranked same-user historical candidate with inspectable score parts."""

    message_id: str
    score: float
    text_similarity: float
    word_similarity: float
    character_similarity: float
    metadata_similarity: float
    exact_entity: bool
    message: Record
    event: Record


class PersonalizedRetriever:
    """Hybrid word/character TF-IDF ranker with personalized candidate filtering."""

    def __init__(self, indexes: DatasetIndexes) -> None:
        self.indexes = indexes
        self._message_ids = tuple(indexes.historical_messages)
        self._row_by_message_id = {
            message_id: index for index, message_id in enumerate(self._message_ids)
        }
        corpus = [
            normalize_text(indexes.historical_messages[message_id]["message_text"])
            for message_id in self._message_ids
        ]
        self._word_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self._character_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            sublinear_tf=True,
            max_features=40_000,
        )
        self._word_matrix: csr_matrix = self._word_vectorizer.fit_transform(corpus).tocsr()
        self._character_matrix: csr_matrix = self._character_vectorizer.fit_transform(
            corpus
        ).tocsr()

    @staticmethod
    def _metadata_similarity(target: Record, candidate: Record) -> tuple[float, bool]:
        exact_entity = conversation_entity(target) == conversation_entity(candidate)
        same_conversation = target["conversation_type"] == candidate["conversation_type"]
        target_media = str(target["media_type"])
        candidate_media = str(candidate["media_type"])
        same_media = bool(target_media) and target_media == candidate_media
        forward_gap = abs(int(target["forwarded_count"]) - int(candidate["forwarded_count"]))

        target_time = target["created_at"]
        candidate_time = candidate["created_at"]
        age_days = max(0.0, float((target_time - candidate_time).total_seconds()) / 86_400)
        recency = exp(-age_days / 180)

        score = (
            0.55 * float(exact_entity)
            + 0.15 * float(same_conversation)
            + 0.10 * float(same_media)
            + 0.05 / (1 + forward_gap)
            + 0.15 * recency
        )
        return score, exact_entity

    def _candidate_records(self, context: MessageContext) -> list[Record]:
        records = [item.message for item in context.historical_messages]
        if context.message["conversation_type"] != "personal":
            return records
        sender_id = context.message["sender_user_id"]
        return [record for record in records if record["sender_user_id"] == sender_id]

    def retrieve(
        self,
        context: MessageContext,
        *,
        augmented_text: str = "",
        limit: int = 10,
    ) -> tuple[RetrievalResult, ...]:
        """Rank same-user historical candidates without using sample labels."""
        candidates = self._candidate_records(context)
        if not candidates or limit <= 0:
            return ()

        query_text = normalize_text(
            " ".join(part for part in (context.message["message_text"], augmented_text) if part)
        )
        row_indices = [self._row_by_message_id[str(record["message_id"])] for record in candidates]
        word_similarity = np.zeros(len(candidates), dtype=float)
        character_similarity = np.zeros(len(candidates), dtype=float)
        if query_text:
            word_query = self._word_vectorizer.transform([query_text])
            character_query = self._character_vectorizer.transform([query_text])
            word_similarity = (self._word_matrix[row_indices] @ word_query.T).toarray().ravel()
            character_similarity = (
                self._character_matrix[row_indices] @ character_query.T
            ).toarray().ravel()

        results: list[RetrievalResult] = []
        for index, candidate in enumerate(candidates):
            metadata_similarity, exact_entity = self._metadata_similarity(
                context.message, candidate
            )
            text_similarity = 0.45 * word_similarity[index] + 0.55 * character_similarity[index]
            score = (
                0.75 * text_similarity + 0.25 * metadata_similarity
                if query_text
                else metadata_similarity
            )
            message_id = str(candidate["message_id"])
            results.append(
                RetrievalResult(
                    message_id=message_id,
                    score=float(score),
                    text_similarity=float(text_similarity),
                    word_similarity=float(word_similarity[index]),
                    character_similarity=float(character_similarity[index]),
                    metadata_similarity=float(metadata_similarity),
                    exact_entity=exact_entity,
                    message=candidate,
                    event=self.indexes.events_by_message[message_id],
                )
            )

        results.sort(
            key=lambda item: (
                item.score,
                item.text_similarity,
                item.message["created_at"],
                item.message_id,
            ),
            reverse=True,
        )
        return tuple(results[:limit])
