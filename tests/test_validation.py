import sys
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.classifier import generate_output
from notification_router.context import DATA_DIR, get_context
from notification_router.pipeline import run_submission
from notification_router.validation import (
    ValidationError,
    validate_messages,
    validate_output,
    write_output_atomic,
)


def test_valid_generated_output_passes_validation():
    messages = pd.read_csv(DATA_DIR / "messages.csv").head(2)
    context = get_context()
    output = pd.DataFrame(
        generate_output(messages.to_dict(orient="records"), context)
    )

    validate_messages(messages)
    validate_output(messages, output, context)


def test_duplicate_message_id_fails_validation():
    messages = pd.read_csv(DATA_DIR / "messages.csv").head(2)
    messages.loc[messages.index[1], "message_id"] = messages.iloc[0]["message_id"]

    with pytest.raises(ValidationError, match="duplicate"):
        validate_messages(messages)


def test_invalid_confidence_fails_output_validation():
    messages = pd.read_csv(DATA_DIR / "messages.csv").head(1)
    context = get_context()
    output = pd.DataFrame(
        generate_output(messages.to_dict(orient="records"), context)
    )
    output.loc[0, "confidence"] = 1.5

    with pytest.raises(ValidationError, match="confidence"):
        validate_output(messages, output, context)


def test_atomic_writer_replaces_complete_csv(tmp_path):
    destination = tmp_path / "output.csv"
    output = pd.DataFrame(
        [
            {
                "message_id": "m1",
                "action": "digest",
                "message_type": "unknown",
                "reason": "Informational.",
                "confidence": 0.6,
                "evidence_message_ids": "none",
            }
        ]
    )

    write_output_atomic(output, destination)

    loaded = pd.read_csv(destination)
    assert loaded.to_dict(orient="records") == output.to_dict(orient="records")


def test_submission_pipeline_validates_before_atomic_publication(tmp_path):
    destination = tmp_path / "output.csv"

    output = run_submission(DATA_DIR, destination)

    published = pd.read_csv(destination)
    messages = pd.read_csv(DATA_DIR / "messages.csv")
    assert list(published.columns) == list(output.columns)
    assert list(published["message_id"]) == list(messages["message_id"])
