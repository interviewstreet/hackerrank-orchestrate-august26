"""Serialize inspectable per-message decision traces as JSON Lines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from schemas import DecisionTrace


def write_decision_traces(path: str | Path, traces: Iterable[DecisionTrace]) -> None:
    """Write one self-contained trace per line for streaming and easy inspection.

    Traces are development artefacts. The required submission remains
    ``output.csv``; JSONL exists so a human can understand context, evidence,
    policy adjustments and the final decision without changing that contract.
    """

    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for trace in traces:
            handle.write(json.dumps(trace.to_dict(), ensure_ascii=False, sort_keys=True))
            handle.write("\n")
