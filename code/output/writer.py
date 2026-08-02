"""Write predictions to dataset/output.csv with the exact required column
order, one row per input message_id.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import List

sys.path.append(str(Path(__file__).resolve().parent.parent))
from data.schemas import OUTPUT_COLUMNS  # noqa: E402


def write_output(rows: List[dict], out_path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(OUTPUT_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in OUTPUT_COLUMNS})
