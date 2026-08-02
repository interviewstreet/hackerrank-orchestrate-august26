from __future__ import annotations

from datetime import datetime
from pathlib import Path

from baseline import route_message
from data_loader import load_dataset
from media_normalizer import ProviderOutput, normalize_message
from schemas import MessageRecord

DATASET = Path(__file__).resolve().parents[2] / "dataset"


class UrgentVoiceProvider:
    def describe_image(self, path: Path) -> ProviderOutput:
        raise AssertionError("image provider should not be used")

    def transcribe_audio(self, path: Path) -> ProviderOutput:
        return ProviderOutput(
            text="Emergency, can you call me right now?",
            quality=0.94,
            method="fixture_transcript",
        )


def test_normalized_voice_flows_through_existing_router() -> None:
    bundle = load_dataset(DATASET)
    message = MessageRecord(
        message_id="synthetic-urgent-voice",
        user_id="u_028",
        conversation_type="personal",
        group_id=None,
        business_id=None,
        sender_user_id="u_041",
        created_at=datetime(2026, 7, 31, 14, 16),
        message_text="",
        media_type="voice",
        media_id="vn_002",
        forwarded_count=0,
    )
    normalized = normalize_message(bundle, message, provider=UrgentVoiceProvider())
    result = route_message(bundle, normalized.message)
    assert result.prediction.message_type == "urgent"
    assert result.prediction.action == "notify"
