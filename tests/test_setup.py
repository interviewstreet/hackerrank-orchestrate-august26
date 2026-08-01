"""Setup, package import, and contract smoke tests."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from notification_router.config import Settings
from notification_router.data.validators import OUTPUT_COLUMNS, validate_dataset_contract
from notification_router.models import Action, MessageType, OutputPrediction
from pydantic import ValidationError


def test_dataset_contract() -> None:
    report = validate_dataset_contract(Settings.from_environment())
    assert report["dataset_files"] == 13
    assert report["message_rows"] == 110
    assert tuple(report["output_columns"]) == OUTPUT_COLUMNS
    assert report["tesseract"]
    assert report["ffmpeg"]


def test_detected_media_executables_exist() -> None:
    settings = Settings.from_environment()
    assert settings.tesseract_cmd and settings.tesseract_cmd.is_file()
    assert settings.ffmpeg_binary and settings.ffmpeg_binary.is_file()


@pytest.mark.parametrize(
    "module_name",
    [
        "notification_router.config",
        "notification_router.models",
        "notification_router.data.loaders",
        "notification_router.data.indexes",
        "notification_router.features.behavior",
        "notification_router.features.text",
        "notification_router.features.metadata",
        "notification_router.features.temporal",
        "notification_router.retrieval.retriever",
        "notification_router.retrieval.evidence",
        "notification_router.safety.detector",
        "notification_router.safety.domains",
        "notification_router.media.ocr",
        "notification_router.media.transcription",
        "notification_router.media.cache",
        "notification_router.media.fusion",
        "notification_router.routing.action_router",
        "notification_router.routing.message_type",
        "notification_router.output.reasons",
        "notification_router.output.confidence",
        "notification_router.output.traces",
        "notification_router.output.writer",
    ],
)
def test_module_imports(module_name: str) -> None:
    assert importlib.import_module(module_name)


def test_output_prediction_schema() -> None:
    prediction = OutputPrediction(
        message_id="message_test",
        action=Action.DIGEST,
        message_type=MessageType.UNKNOWN,
        reason="Setup validation prediction.",
        confidence=0.5,
        evidence_message_ids="",
    )
    assert prediction.evidence_message_ids == "none"


def test_output_prediction_rejects_invalid_confidence() -> None:
    with pytest.raises(ValidationError):
        OutputPrediction(
            message_id="message_test",
            action=Action.NOTIFY,
            message_type=MessageType.URGENT,
            reason="Invalid confidence test.",
            confidence=1.01,
            evidence_message_ids="none",
        )


def test_project_paths_are_repo_relative() -> None:
    settings = Settings.from_environment()
    assert settings.dataset_dir == settings.repo_root / "dataset"
    assert settings.repo_root == Path(__file__).resolve().parents[1]
