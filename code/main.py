from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.classifier import classify_message, generate_output
from notification_router.pipeline import run_submission


def main() -> None:
    run_submission()


if __name__ == "__main__":
    main()
