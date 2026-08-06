from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

from notification_router.classifier import classify_message_with_trace
from notification_router.context import DatasetContext
from notification_router.validation import validate_messages, validate_output


def run_replay_harness(
    messages: pd.DataFrame,
    context: DatasetContext,
    verify_determinism: bool = True,
) -> dict[str, Any]:
    validate_messages(messages)
    records = messages.to_dict(orient="records")
    traces = [
        classify_message_with_trace(message, context)
        for message in records
    ]
    output = pd.DataFrame(trace.output for trace in traces)
    validate_output(messages, output, context)

    deterministic = True
    if verify_determinism:
        replay = [
            classify_message_with_trace(message, context).output
            for message in records
        ]
        deterministic = replay == output.to_dict(orient="records")

    uncertainty_reasons = Counter(
        reason
        for trace in traces
        for reason in trace.context.uncertainty.reasons
    )
    return {
        "rows": len(output),
        "contract_valid": True,
        "deterministic": deterministic,
        "review": {
            "triggered": sum(trace.review.triggered for trace in traces),
            "changed": sum(trace.review.changed for trace in traces),
            "max_passes": max(
                (trace.review.passes for trace in traces),
                default=0,
            ),
        },
        "uncertainty_reasons": dict(
            sorted(uncertainty_reasons.items())
        ),
        "media_status": dict(
            sorted(
                Counter(
                    trace.context.media.status for trace in traces
                ).items()
            )
        ),
        "policy_rules": dict(
            sorted(
                Counter(
                    trace.review.decision.rule_id for trace in traces
                ).items()
            )
        ),
        "evidence_coverage": round(
            sum(bool(trace.evidence.message_ids) for trace in traces)
            / max(len(traces), 1),
            4,
        ),
        "confidence": {
            "min": float(output["confidence"].min()),
            "median": float(output["confidence"].median()),
            "max": float(output["confidence"].max()),
        },
    }
