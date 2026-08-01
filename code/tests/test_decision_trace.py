from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from baseline import route_message
from data_loader import load_dataset
from decision_trace import write_decision_traces
from schemas import MessageRecord


DATASET = Path(__file__).resolve().parents[2] / "dataset"


def test_trace_records_context_and_decisive_factors() -> None:
    bundle = load_dataset(DATASET)
    message = MessageRecord(
        message_id="synthetic-opted-out-promotion",
        user_id="u_001",
        conversation_type="business",
        group_id=None,
        business_id="business_003",
        sender_user_id=None,
        created_at=datetime(2026, 7, 20, 12, 0),
        message_text="Limited time sale: 40% off this weekend.",
        media_type=None,
        media_id=None,
        forwarded_count=0,
    )

    result = route_message(bundle, message)

    assert result.prediction.action == "mute"
    assert result.prediction.message_type == "promotion"
    assert result.trace.context.business.promotion_opt_out
    assert "PROMOTION_OPT_OUT" in result.trace.decisive_factors
    assert result.trace.to_prediction_row() == result.prediction


def test_trace_writer_outputs_jsonl(tmp_path: Path) -> None:
    bundle = load_dataset(DATASET)
    result = route_message(bundle, bundle.messages[0])
    trace_path = tmp_path / "traces.jsonl"

    write_decision_traces(trace_path, [result.trace])

    lines = trace_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["message_id"] == bundle.messages[0].message_id
    assert payload["trace_version"] == "1.0"
    assert payload["decisive_factors"]
    assert payload["context"]["recipient"]["notification_fatigue"] >= 0.0
