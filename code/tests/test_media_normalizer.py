from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pytest

from data_loader import load_dataset
from media_cache import JsonMediaCache
from media_normalizer import MediaNormalizationError, ProviderOutput, normalize_message
from schemas import MessageRecord

DATASET = Path(__file__).resolve().parents[2] / "dataset"


@dataclass
class FakeProvider:
    image_text: str = "Poster says the event starts at 6 PM today."
    voice_text: str = "Please call me urgently right now."
    image_calls: int = 0
    voice_calls: int = 0
    fail: bool = False

    def describe_image(self, path: Path) -> ProviderOutput:
        self.image_calls += 1
        if self.fail:
            raise RuntimeError("image provider failed")
        return ProviderOutput(
            text=self.image_text,
            quality=0.88,
            method="fake_image",
            model="fake-model",
        )

    def transcribe_audio(self, path: Path) -> ProviderOutput:
        self.voice_calls += 1
        if self.fail:
            raise RuntimeError("voice provider failed")
        return ProviderOutput(
            text=self.voice_text,
            quality=0.92,
            method="fake_voice",
            model="fake-model",
        )


def _voice_message() -> MessageRecord:
    return MessageRecord(
        message_id="synthetic-voice",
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


def _image_message() -> MessageRecord:
    return MessageRecord(
        message_id="synthetic-image",
        user_id="u_006",
        conversation_type="group",
        group_id="group_003",
        business_id=None,
        sender_user_id="u_045",
        created_at=datetime(2026, 7, 31, 14, 41),
        message_text="School circular attached.",
        media_type="image",
        media_id="img_011",
        forwarded_count=0,
    )


def test_text_message_passes_through_without_provider() -> None:
    bundle = load_dataset(DATASET)
    message = bundle.messages[0]
    result = normalize_message(bundle, message, provider=None)
    assert result.message == message
    assert result.content.status == "text_only"
    assert result.content.extraction_quality == 1.0


def test_voice_transcript_becomes_routable_text() -> None:
    bundle = load_dataset(DATASET)
    provider = FakeProvider()
    result = normalize_message(bundle, _voice_message(), provider=provider)
    assert result.message.message_text == provider.voice_text
    assert result.content.status == "normalized"
    assert result.content.extraction_quality == 0.92
    assert provider.voice_calls == 1


def test_image_description_is_combined_with_sender_caption() -> None:
    bundle = load_dataset(DATASET)
    provider = FakeProvider()
    result = normalize_message(bundle, _image_message(), provider=provider)
    assert "School circular attached." in result.message.message_text
    assert "[Image content]" in result.message.message_text
    assert provider.image_text in result.message.message_text


def test_cache_prevents_duplicate_provider_calls(tmp_path: Path) -> None:
    bundle = load_dataset(DATASET)
    provider = FakeProvider()
    cache_path = tmp_path / "media-cache.json"
    cache = JsonMediaCache(cache_path)
    first = normalize_message(bundle, _voice_message(), provider=provider, cache=cache)
    cache.flush()
    calls_after_fill = provider.voice_calls

    cached = normalize_message(
        bundle,
        _voice_message(),
        provider=None,
        cache=JsonMediaCache(cache_path),
    )
    assert cached.content.cache_hit
    assert cached.message.message_text == first.message.message_text
    assert provider.voice_calls == calls_after_fill


def test_optional_failure_preserves_caption_and_records_error() -> None:
    bundle = load_dataset(DATASET)
    result = normalize_message(bundle, _image_message(), provider=FakeProvider(fail=True))
    assert result.message.message_text == "School circular attached."
    assert result.content.status == "failed"
    assert result.content.extraction_quality == 0.35
    assert "provider failed" in (result.content.error or "")


def test_required_mode_rejects_unavailable_voice_content() -> None:
    bundle = load_dataset(DATASET)
    with pytest.raises(MediaNormalizationError, match="Could not normalize"):
        normalize_message(bundle, _voice_message(), provider=None, required=True)
