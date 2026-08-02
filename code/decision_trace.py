from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from schemas import DecisionTrace


def write_decision_traces(path: str | Path, traces: Iterable[DecisionTrace]) -> None:
    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for trace in traces:
            handle.write(json.dumps(trace.to_dict(), ensure_ascii=False, sort_keys=True))
            handle.write("\n")
