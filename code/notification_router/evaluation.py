from __future__ import annotations

from typing import Any

import pandas as pd

from notification_router.classifier import generate_output
from notification_router.context import DatasetContext


def _accuracy(expected: pd.Series, predicted: pd.Series) -> float:
    return round(float((expected == predicted).mean()), 4)


def evaluate_samples(
    samples: pd.DataFrame,
    context: DatasetContext,
) -> dict[str, Any]:
    predictions = pd.DataFrame(
        generate_output(samples.to_dict(orient="records"), context)
    )
    action_matches = predictions["action"] == samples["action"]
    type_matches = predictions["message_type"] == samples["message_type"]

    media: dict[str, Any] = {}
    for media_type in ("text", "image", "voice"):
        mask = (
            samples["media_type"].isna()
            if media_type == "text"
            else samples["media_type"] == media_type
        )
        if not mask.any():
            continue
        media[media_type] = {
            "count": int(mask.sum()),
            "action_accuracy": _accuracy(
                samples.loc[mask, "action"],
                predictions.loc[mask, "action"],
            ),
            "type_accuracy": _accuracy(
                samples.loc[mask, "message_type"],
                predictions.loc[mask, "message_type"],
            ),
        }

    confidence_buckets = {}
    buckets = pd.cut(
        predictions["confidence"],
        bins=[0.0, 0.6, 0.75, 0.9, 1.0],
        include_lowest=True,
    )
    for bucket in buckets.cat.categories:
        mask = buckets == bucket
        if mask.any():
            confidence_buckets[str(bucket)] = {
                "count": int(mask.sum()),
                "joint_accuracy": round(
                    float((action_matches[mask] & type_matches[mask]).mean()),
                    4,
                ),
            }

    return {
        "rows": len(samples),
        "action_accuracy": round(float(action_matches.mean()), 4),
        "type_accuracy": round(float(type_matches.mean()), 4),
        "joint_accuracy": round(
            float((action_matches & type_matches).mean()),
            4,
        ),
        "action_distribution": {
            str(key): int(value)
            for key, value in predictions["action"].value_counts().items()
        },
        "confidence": {
            "min": float(predictions["confidence"].min()),
            "median": float(predictions["confidence"].median()),
            "max": float(predictions["confidence"].max()),
        },
        "confidence_buckets": confidence_buckets,
        "media": media,
    }
