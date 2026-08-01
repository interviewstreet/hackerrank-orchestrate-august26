"""Content caching, extraction, fusion, and multimodal routing tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from notification_router.config import Settings
from notification_router.data import build_indexes, load_dataset
from notification_router.media import (
    MediaCache,
    MediaProcessor,
    MediaSignal,
    TesseractOcrExtractor,
    WhisperTranscriber,
)
from notification_router.media.fusion import _caption_overlap
from notification_router.models import Action, MessageType
from notification_router.retrieval import EvidenceSelector, PersonalizedRetriever
from notification_router.routing import (
    ContextualRouter,
    MultimodalRouter,
    RetrievalBehaviorRouter,
)


def _settings(tmp_path: Path) -> Settings:
    return replace(
        Settings.from_environment(),
        cache_dir=tmp_path / "cache",
        tesseract_cmd=tmp_path / "tesseract",
    )


def test_media_cache_keys_content_and_namespace(tmp_path: Path) -> None:
    media = tmp_path / "media.bin"
    media.write_bytes(b"first")
    cache = MediaCache(tmp_path / "cache")

    first = cache.lookup(media, "extractor-v1")
    assert not first.hit
    cache.store("extractor-v1", first.key, {"value": 7})
    assert cache.lookup(media, "extractor-v1").payload == {
        "cache_key": first.key,
        "value": 7,
    }
    assert cache.lookup(media, "extractor-v2").key != first.key

    media.write_bytes(b"second")
    assert cache.lookup(media, "extractor-v1").key != first.key


def test_caption_overlap_measures_smaller_signal_coverage() -> None:
    overlap = _caption_overlap(
        "Please review the field trip consent form",
        "FIELD TRIP CONSENT FORM transportation school bus parent signature legal terms",
    )
    assert overlap is not None
    assert overlap >= 0.5


def test_ocr_selects_best_variant_and_reuses_cache(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from notification_router.media import ocr as ocr_module

    image_path = tmp_path / "poster.jpg"
    image_path.write_bytes(b"image-content")
    settings = _settings(tmp_path)
    monkeypatch.setattr(
        ocr_module.cv2,
        "imread",
        lambda *_args, **_kwargs: np.zeros((20, 20, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        ocr_module,
        "_prepared_images",
        lambda _image: (("first", np.zeros((2, 2)), 6), ("second", np.ones((2, 2)), 11)),
    )
    monkeypatch.setattr(
        ocr_module,
        "_read_variant",
        lambda image, _psm: (
            ("urgent water shutdown", 0.91, 3)
            if image.max() == 1
            else ("weak", 0.2, 1)
        ),
    )
    extractor = TesseractOcrExtractor(settings)

    first = extractor.extract(image_path)
    second = extractor.extract(image_path)
    assert first.status == "ok"
    assert first.text == "urgent water shutdown"
    assert not first.cache_hit
    assert second.cache_hit
    assert second.text == first.text


def test_transcription_is_lazy_and_cached(tmp_path: Path) -> None:
    audio_path = tmp_path / "voice.mp3"
    audio_path.write_bytes(b"audio-content")
    calls: list[str] = []

    class FakeModel:
        def transcribe(self, path: str, **_kwargs):  # type: ignore[no-untyped-def]
            calls.append(path)
            segments = iter(
                [SimpleNamespace(text=" Please join"), SimpleNamespace(text=" right now ")]
            )
            info = SimpleNamespace(language="en", language_probability=0.97, duration=4.2)
            return segments, info

    transcriber = WhisperTranscriber(
        _settings(tmp_path), model_factory=lambda: FakeModel()
    )
    first = transcriber.extract(audio_path)
    second = transcriber.extract(audio_path)
    assert first.text == "Please join right now"
    assert first.language == "en"
    assert not first.cache_hit
    assert second.cache_hit
    assert calls == [str(audio_path)]


def test_multimodal_router_uses_extracted_voice_text() -> None:
    settings = Settings.from_environment()
    tables = load_dataset(settings)
    indexes = build_indexes(tables, settings)
    context = indexes.context_for_sample("sample_msg_042")

    class FakeProcessor:
        def process(self, _context):  # type: ignore[no-untyped-def]
            return MediaSignal(
                media_type="voice",
                media_id="vn_002",
                caption="",
                extracted_text="Please join the incident bridge right now, this cannot wait.",
                routing_text="Please join the incident bridge right now, this cannot wait.",
                status="ok",
                quality=0.98,
                language="en",
                caption_overlap=None,
                conflict=False,
                cache_key="test",
                cache_hit=True,
                error="",
            )

    contextual = ContextualRouter(
        RetrievalBehaviorRouter(PersonalizedRetriever(indexes), EvidenceSelector(indexes))
    )
    router = MultimodalRouter(contextual, FakeProcessor())  # type: ignore[arg-type]
    prediction, signal = router.predict_with_signal(context)
    assert signal.available
    assert prediction.action == Action.NOTIFY
    assert prediction.message_type == MessageType.URGENT


def test_processor_returns_explicit_missing_path_error() -> None:
    class UnusedExtractor:
        def extract(self, _path):  # type: ignore[no-untyped-def]
            raise AssertionError("extractor should not be called")

    settings = Settings.from_environment()
    tables = load_dataset(settings)
    indexes = build_indexes(tables, settings)
    context = replace(indexes.context_for_sample("sample_msg_042"), media_path=None)
    processor = MediaProcessor(UnusedExtractor(), UnusedExtractor())  # type: ignore[arg-type]
    signal = processor.process(context)
    assert signal.status == "error"
    assert signal.error == "Media path is missing"
