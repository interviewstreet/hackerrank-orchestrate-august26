"""Solved and target evidence relevance diagnostics."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.config import Settings  # noqa: E402
from notification_router.data import build_indexes, load_dataset  # noqa: E402
from notification_router.pipeline import (  # noqa: E402
    build_production_router,
    predict_target_messages,
)


def _ids(value: str) -> tuple[str, ...]:
    return tuple(item for item in value.split(";") if item and item != "none")


def main() -> int:
    """Print evidence hit, depth, rank, score, and no-evidence diagnostics."""
    settings = Settings.from_environment()
    tables = load_dataset(settings)
    indexes = build_indexes(tables, settings)
    router = build_production_router(settings, indexes)
    retriever = router.contextual_router.retrieval_router.retriever

    sample_details: list[dict[str, object]] = []
    sample_depths: Counter[int] = Counter()
    third_scores: list[float] = []
    for row in tables.sample_messages.to_dict(orient="records"):
        message_id = str(row["message_id"])
        context = indexes.context_for_sample(message_id)
        prediction, signal = router.predict_with_signal(context)
        expected = _ids(str(row["evidence_message_ids"]))
        selected = _ids(prediction.evidence_message_ids)
        sample_depths[len(selected)] += 1
        ranked = retriever.retrieve(
            context,
            augmented_text=signal.routing_text if signal.available else "",
            limit=10,
        )
        rank_by_id = {
            result.message_id: (rank, result)
            for rank, result in enumerate(ranked, start=1)
        }
        selected_scores = [
            round(rank_by_id[item][1].score, 6)
            for item in selected
            if item in rank_by_id
        ]
        if len(selected_scores) >= 3:
            third_scores.append(selected_scores[2])
        expected_ranks = {
            item: rank_by_id[item][0] if item in rank_by_id else None for item in expected
        }
        hit = bool(set(expected) & set(selected)) if expected else not selected
        if not hit or not expected or len(selected) >= 3:
            sample_details.append(
                {
                    "message_id": message_id,
                    "expected": expected,
                    "selected": selected,
                    "hit": hit,
                    "expected_ranks": expected_ranks,
                    "selected_scores": selected_scores,
                    "top_score": round(ranked[0].score, 6) if ranked else None,
                    "top_text_similarity": (
                        round(ranked[0].text_similarity, 6) if ranked else None
                    ),
                    "top_exact_entity": ranked[0].exact_entity if ranked else None,
                }
            )

    target_result = predict_target_messages(tables, indexes, router)
    target_depths = Counter(
        len(_ids(prediction.evidence_message_ids))
        for prediction in target_result.predictions
    )
    report = {
        "sample_depths": dict(sorted(sample_depths.items())),
        "sample_review_rows": sample_details,
        "sample_third_score": {
            "minimum": min(third_scores) if third_scores else None,
            "mean": round(mean(third_scores), 6) if third_scores else None,
            "maximum": max(third_scores) if third_scores else None,
        },
        "target_depths": dict(sorted(target_depths.items())),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
