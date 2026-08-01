"""Cross-file integrity tests for all participant-facing data."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
import pytest
from notification_router.config import Settings


@pytest.fixture(scope="module")
def dataset_dir():  # type: ignore[no-untyped-def]
    return Settings.from_environment().dataset_dir


def _read(dataset_dir, name: str) -> pd.DataFrame:  # type: ignore[no-untyped-def]
    return pd.read_csv(dataset_dir / name, dtype=str, keep_default_na=False)


def _nonempty(values: Iterable[str]) -> set[str]:
    return {value for value in values if value}


def test_template_matches_target_ids_and_order(dataset_dir) -> None:  # type: ignore[no-untyped-def]
    messages = _read(dataset_dir, "messages.csv")
    template = _read(dataset_dir, "output.csv")
    assert messages["message_id"].tolist() == template["message_id"].tolist()
    assert messages["message_id"].is_unique


def test_message_events_reference_same_user_history(dataset_dir) -> None:  # type: ignore[no-untyped-def]
    history = _read(dataset_dir, "message_history.csv").set_index("message_id")
    events = _read(dataset_dir, "message_events.csv")
    assert len(events) == len(history)
    assert set(events["message_id"]) == set(history.index)
    for event in events.itertuples(index=False):
        assert history.loc[event.message_id, "user_id"] == event.user_id


def test_group_and_business_foreign_keys(dataset_dir) -> None:  # type: ignore[no-untyped-def]
    groups = set(_read(dataset_dir, "groups.csv")["group_id"])
    businesses = set(_read(dataset_dir, "business_accounts.csv")["business_id"])
    for filename in ("messages.csv", "sample_messages.csv", "message_history.csv"):
        frame = _read(dataset_dir, filename)
        assert _nonempty(frame["group_id"]).issubset(groups)
        assert _nonempty(frame["business_id"]).issubset(businesses)


def test_media_references_and_files_exist(dataset_dir) -> None:  # type: ignore[no-untyped-def]
    images = _read(dataset_dir, "images.csv")
    voices = _read(dataset_dir, "voice_notes.csv")
    image_ids = set(images["image_id"])
    voice_ids = set(voices["voice_note_id"])

    for filename in ("messages.csv", "sample_messages.csv", "message_history.csv"):
        frame = _read(dataset_dir, filename)
        assert set(frame.loc[frame["media_type"] == "image", "media_id"]).issubset(image_ids)
        assert set(frame.loc[frame["media_type"] == "voice", "media_id"]).issubset(voice_ids)

    for row in images.itertuples(index=False):
        assert (dataset_dir / row.file_path).is_file()
    for row in voices.itertuples(index=False):
        assert (dataset_dir / row.file_path).is_file()


def test_sample_evidence_is_valid_and_user_owned(dataset_dir) -> None:  # type: ignore[no-untyped-def]
    history = _read(dataset_dir, "message_history.csv").set_index("message_id")
    samples = _read(dataset_dir, "sample_messages.csv")
    for sample in samples.itertuples(index=False):
        if sample.evidence_message_ids == "none":
            continue
        for evidence_id in sample.evidence_message_ids.split(";"):
            assert evidence_id in history.index
            assert history.loc[evidence_id, "user_id"] == sample.user_id


def test_all_target_users_have_history(dataset_dir) -> None:  # type: ignore[no-untyped-def]
    targets = _read(dataset_dir, "messages.csv")
    history_users = set(_read(dataset_dir, "message_history.csv")["user_id"])
    assert set(targets["user_id"]).issubset(history_users)
