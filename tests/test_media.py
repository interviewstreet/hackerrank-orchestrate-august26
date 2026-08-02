import sys
from pathlib import Path

import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.classifier import classify_message
from notification_router.context import DatasetContext
from notification_router.media import extract_media_content
import notification_router.media as media_module


def _context(data_dir: Path, images=None, voice_notes=None) -> DatasetContext:
    return DatasetContext(
        users=pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "notifications_dismissed_30d": 0,
                    "messages_reported_30d": 0,
                }
            ]
        ),
        groups=pd.DataFrame(columns=["group_id", "group_type"]),
        group_members=pd.DataFrame(columns=["group_id", "user_id", "role"]),
        business_accounts=pd.DataFrame(columns=["business_id", "verified"]),
        user_business_history=pd.DataFrame(
            columns=["user_id", "business_id", "allows_promotions"]
        ),
        message_history=pd.DataFrame(
            columns=[
                "message_id",
                "user_id",
                "created_at",
                "conversation_type",
                "group_id",
                "business_id",
                "sender_user_id",
                "message_text",
            ]
        ),
        message_events=pd.DataFrame(
            columns=[
                "user_id",
                "message_id",
                "message_opened",
                "message_replied",
                "notification_dismissed",
                "muted_after_message",
                "message_reported",
            ]
        ),
        images=images if images is not None else pd.DataFrame(
            columns=["image_id", "file_path"]
        ),
        voice_notes=voice_notes if voice_notes is not None else pd.DataFrame(
            columns=["voice_note_id", "file_path"]
        ),
        data_dir=data_dir,
    )


def test_image_ocr_is_merged_with_caption(tmp_path, monkeypatch):
    image_dir = tmp_path / "media" / "images"
    image_dir.mkdir(parents=True)
    image_path = image_dir / "poster.jpg"
    image_path.write_bytes(b"image")
    context = _context(
        tmp_path,
        images=pd.DataFrame(
            [{"image_id": "img1", "file_path": "media/images/poster.jpg"}]
        ),
    )
    monkeypatch.setattr(
        media_module,
        "_extract_image_text",
        lambda path, modified: "Limited time offer",
    )

    content = extract_media_content(
        {
            "message_text": "Poster attached",
            "media_type": "image",
            "media_id": "img1",
        },
        context,
    )

    assert content.status == "ocr_extracted"
    assert "Poster attached" in content.text
    assert "Limited time offer" in content.text
    assert content.confidence_cap < 1


def test_voice_without_transcript_uses_metadata_fallback(tmp_path, monkeypatch):
    audio_dir = tmp_path / "media" / "audio"
    audio_dir.mkdir(parents=True)
    audio_path = audio_dir / "note.mp3"
    audio_path.write_bytes(b"audio")
    context = _context(
        tmp_path,
        voice_notes=pd.DataFrame(
            [{"voice_note_id": "vn1", "file_path": "media/audio/note.mp3"}]
        ),
    )
    monkeypatch.setattr(
        media_module,
        "_audio_duration",
        lambda path, modified: 12.5,
    )

    content = extract_media_content(
        {
            "message_text": "",
            "media_type": "voice",
            "media_id": "vn1",
        },
        context,
    )

    assert content.status == "metadata_only"
    assert content.text == ""
    assert content.duration_seconds == 12.5
    assert content.confidence_cap == 0.6


def test_voice_sidecar_transcript_is_used(tmp_path, monkeypatch):
    audio_dir = tmp_path / "media" / "audio"
    audio_dir.mkdir(parents=True)
    audio_path = audio_dir / "note.mp3"
    audio_path.write_bytes(b"audio")
    audio_path.with_suffix(".txt").write_text(
        "School bus leaves in ten minutes.",
        encoding="utf-8",
    )
    context = _context(
        tmp_path,
        voice_notes=pd.DataFrame(
            [{"voice_note_id": "vn1", "file_path": "media/audio/note.mp3"}]
        ),
    )
    monkeypatch.setattr(
        media_module,
        "_audio_duration",
        lambda path, modified: 8.0,
    )

    content = extract_media_content(
        {
            "message_text": "",
            "media_type": "voice",
            "media_id": "vn1",
        },
        context,
    )

    assert content.status == "transcript_extracted"
    assert "School bus" in content.text
    assert 0.6 < content.confidence_cap <= 0.88
    assert content.extraction_confidence > 0


def test_ocr_promotion_changes_media_classification(tmp_path, monkeypatch):
    image_dir = tmp_path / "media" / "images"
    image_dir.mkdir(parents=True)
    image_path = image_dir / "sale.jpg"
    image_path.write_bytes(b"image")
    context = _context(
        tmp_path,
        images=pd.DataFrame(
            [{"image_id": "img1", "file_path": "media/images/sale.jpg"}]
        ),
    )
    monkeypatch.setattr(
        media_module,
        "_extract_image_text",
        lambda path, modified: "Limited time offer, 50% off",
    )
    message = {
        "message_id": "image-sale",
        "user_id": "u1",
        "conversation_type": "business",
        "business_id": "unknown-business",
        "created_at": "2026-08-01 10:00",
        "message_text": "",
        "media_type": "image",
        "media_id": "img1",
        "forwarded_count": 0,
    }

    result = classify_message(message, context)

    assert result["message_type"] == "promotion"
    assert result["action"] in {"digest", "mute"}
    assert result["confidence"] <= 0.88


def test_image_quality_hash_and_caption_conflict_are_exposed(
    tmp_path,
    monkeypatch,
):
    image_dir = tmp_path / "media" / "images"
    image_dir.mkdir(parents=True)
    image_path = image_dir / "small.png"
    Image.new("RGB", (120, 80), "white").save(image_path)
    context = _context(
        tmp_path,
        images=pd.DataFrame(
            [{"image_id": "img1", "file_path": "media/images/small.png"}]
        ),
    )
    monkeypatch.setattr(
        media_module,
        "_extract_image_text",
        lambda path, media_hash: "Limited time discount offer",
    )

    content = extract_media_content(
        {
            "message_text": "Payment invoice attached",
            "media_type": "image",
            "media_id": "img1",
        },
        context,
    )

    assert len(content.content_hash) == 64
    assert content.width == 120
    assert content.height == 80
    assert "low_resolution" in content.quality_flags
    assert content.promotional_content
    assert content.content_conflict
    assert content.confidence_cap <= 0.68
