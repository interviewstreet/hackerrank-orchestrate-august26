from __future__ import annotations

from pathlib import Path

import pandas as pd

from notification_router.classifier import generate_output
from notification_router.context import DATA_DIR, get_context
from notification_router.validation import (
    validate_context,
    validate_dataset_files,
    validate_messages,
    validate_output,
    write_output_atomic,
)


def build_validated_output(
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    validate_dataset_files(data_dir)
    messages = pd.read_csv(data_dir / "messages.csv")
    context = get_context(data_dir)
    validate_messages(messages)
    validate_context(context)

    output = pd.DataFrame(
        generate_output(
            messages.to_dict(orient="records"),
            context,
        )
    )
    validate_output(messages, output, context)
    return output


def run_submission(
    data_dir: Path = DATA_DIR,
    output_path: Path | None = None,
) -> pd.DataFrame:
    output = build_validated_output(data_dir)
    write_output_atomic(
        output,
        output_path or data_dir / "output.csv",
    )
    return output
