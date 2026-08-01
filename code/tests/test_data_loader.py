from __future__ import annotations

from pathlib import Path

from data_loader import load_dataset


DATASET = Path(__file__).resolve().parents[2] / "dataset"


def test_loads_participant_dataset() -> None:
    bundle = load_dataset(DATASET)

    assert len(bundle.messages) == 110
    assert len(bundle.sample_rows) == 30
    assert len(bundle.historical_records) == 412
    assert len(bundle.images) == 20
    assert len(bundle.voice_notes) == 13


def test_history_events_are_recipient_consistent() -> None:
    bundle = load_dataset(DATASET)

    assert all(
        record.message.user_id == record.event["user_id"]
        for record in bundle.historical_records
    )


def test_current_media_references_exist() -> None:
    bundle = load_dataset(DATASET)

    for message in bundle.messages:
        if message.media_type == "image":
            assert message.media_id in bundle.images
        if message.media_type == "voice":
            assert message.media_id in bundle.voice_notes
