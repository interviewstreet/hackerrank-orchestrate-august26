from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.context import DATA_DIR, get_context
from notification_router.harness import run_replay_harness


def main() -> None:
    messages = pd.read_csv(DATA_DIR / "messages.csv")
    report = run_replay_harness(messages, get_context())
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
