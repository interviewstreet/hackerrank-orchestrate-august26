"""Conflict-aware caption, OCR, and transcript fusion."""

from __future__ import annotations

import re
from dataclasses import dataclass

from notification_router.config import Settings
from notification_router.data.indexes import MessageContext
from notification_router.features.text import normalize_text
from notification_router.media.cache import MediaCache
from notification_router.media.ocr import OcrResult, TesseractOcrExtractor
from notification_router.media.transcription import TranscriptionResult, WhisperTranscriber

TOKEN_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "at",
    "be",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "with",
    "you",
    "your",
}


@dataclass(frozen=True, slots=True)
class MediaSignal:
    """Separated media signal plus quality and conflict metadata."""

    media_type: str
    media_id: str
    caption: str
    extracted_text: str
    routing_text: str
    status: str
    quality: float
    language: str
    caption_overlap: float | None
    conflict: bool
    cache_key: str
    cache_hit: bool
    error: str

    @property
    def available(self) -> bool:
        return self.status == "ok" and bool(self.extracted_text)


def _content_tokens(text: str) -> set[str]:
    return {
        token
        for token in TOKEN_PATTERN.findall(normalize_text(text))
        if len(token) > 2 and token not in STOPWORDS
    }


def _caption_overlap(caption: str, extracted: str) -> float | None:
    caption_tokens = _content_tokens(caption)
    extracted_tokens = _content_tokens(extracted)
    if not caption_tokens or not extracted_tokens:
        return None
    return len(caption_tokens & extracted_tokens) / min(
        len(caption_tokens), len(extracted_tokens)
    )


def _signal_from_ocr(context: MessageContext, result: OcrResult) -> MediaSignal:
    caption = str(context.message["message_text"]).strip()
    overlap = _caption_overlap(caption, result.text)
    conflict = bool(
        overlap is not None
        and overlap < 0.05
        and len(_content_tokens(caption)) >= 4
        and len(_content_tokens(result.text)) >= 4
    )
    status = "low_quality" if result.status == "ok" and result.confidence < 0.45 else result.status
    return MediaSignal(
        media_type="image",
        media_id=str(context.message["media_id"]),
        caption=caption,
        extracted_text=result.text,
        routing_text=result.text,
        status=status,
        quality=result.confidence,
        language="eng",
        caption_overlap=round(overlap, 4) if overlap is not None else None,
        conflict=conflict,
        cache_key=result.cache_key,
        cache_hit=result.cache_hit,
        error=result.error,
    )


def _signal_from_transcript(
    context: MessageContext, result: TranscriptionResult
) -> MediaSignal:
    caption = str(context.message["message_text"]).strip()
    overlap = _caption_overlap(caption, result.text)
    conflict = bool(
        overlap is not None
        and overlap < 0.05
        and len(_content_tokens(caption)) >= 4
        and len(_content_tokens(result.text)) >= 4
    )
    return MediaSignal(
        media_type="voice",
        media_id=str(context.message["media_id"]),
        caption=caption,
        extracted_text=result.text,
        routing_text=result.text,
        status=result.status,
        quality=result.language_probability,
        language=result.language,
        caption_overlap=round(overlap, 4) if overlap is not None else None,
        conflict=conflict,
        cache_key=result.cache_key,
        cache_hit=result.cache_hit,
        error=result.error,
    )


class MediaProcessor:
    """Resolve a message's media path and run the matching cached extractor."""

    def __init__(
        self,
        ocr: TesseractOcrExtractor,
        transcriber: WhisperTranscriber,
    ) -> None:
        self.ocr = ocr
        self.transcriber = transcriber

    def process(self, context: MessageContext) -> MediaSignal:
        """Return one inspectable signal, including explicit no-media/failure states."""
        media_type = str(context.message["media_type"])
        media_id = str(context.message["media_id"])
        caption = str(context.message["message_text"]).strip()
        if not media_type:
            return MediaSignal(
                media_type="text",
                media_id="",
                caption=caption,
                extracted_text="",
                routing_text="",
                status="not_applicable",
                quality=1.0,
                language="",
                caption_overlap=None,
                conflict=False,
                cache_key="",
                cache_hit=False,
                error="",
            )
        if context.media_path is None:
            return MediaSignal(
                media_type=media_type,
                media_id=media_id,
                caption=caption,
                extracted_text="",
                routing_text="",
                status="error",
                quality=0.0,
                language="",
                caption_overlap=None,
                conflict=False,
                cache_key="",
                cache_hit=False,
                error="Media path is missing",
            )
        if media_type == "image":
            return _signal_from_ocr(context, self.ocr.extract(context.media_path))
        if media_type == "voice":
            return _signal_from_transcript(
                context, self.transcriber.extract(context.media_path)
            )
        return MediaSignal(
            media_type=media_type,
            media_id=media_id,
            caption=caption,
            extracted_text="",
            routing_text="",
            status="error",
            quality=0.0,
            language="",
            caption_overlap=None,
            conflict=False,
            cache_key="",
            cache_hit=False,
            error=f"Unsupported media type: {media_type}",
        )


def build_media_processor(settings: Settings) -> MediaProcessor:
    """Build the production processor with one shared content cache."""
    cache = MediaCache(settings.cache_dir / "media")
    return MediaProcessor(
        TesseractOcrExtractor(settings, cache),
        WhisperTranscriber(settings, cache),
    )
