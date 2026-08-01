"""Row-level failure analysis and decision-trace reports."""

from __future__ import annotations

from typing import Any

import pandas as pd
from notification_router.models import OutputPrediction


def collect_errors(
    expected: pd.DataFrame, predictions: list[OutputPrediction]
) -> list[dict[str, Any]]:
    """Return compact row-level action/type errors for inspection."""
    prediction_by_id = {prediction.message_id: prediction for prediction in predictions}
    errors: list[dict[str, Any]] = []
    for row in expected.to_dict(orient="records"):
        prediction = prediction_by_id[str(row["message_id"])]
        if (
            prediction.action.value == row["action"]
            and prediction.message_type.value == row["message_type"]
        ):
            continue
        errors.append(
            {
                "message_id": row["message_id"],
                "expected_action": row["action"],
                "predicted_action": prediction.action.value,
                "expected_type": row["message_type"],
                "predicted_type": prediction.message_type.value,
                "confidence": prediction.confidence,
                "evidence_message_ids": prediction.evidence_message_ids,
            }
        )
    return errors
