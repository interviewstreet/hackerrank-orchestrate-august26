"""
media_processor.py

Responsible ONLY for normalizing media metadata already resolved by
ContextBuilder into clean, structured dataclasses.

This module performs pure data normalization over dictionaries already
present on MessageContext (context.image, context.voice_note). It does
NOT perform OCR, speech recognition, LLM calls, Gemini calls, vision
model inference, audio transcription, classification, spam detection,
notification scoring, priority estimation, confidence estimation,
feature engineering, or any other business logic. It does NOT access
the Dataset, perform lookups, read files from disk, inspect media
content, or perform any reasoning, classification, or scoring.

Given a MessageContext (produced by context_builder.py), MediaProcessor
returns a ProcessedMedia object containing normalized image and voice
metadata plus a lightweight, directly-observable summary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from context_builder import MessageContext

#: Type alias for a single record represented as a plain dictionary.
Record = dict[str, Any]


@dataclass
class ImageMedia:
    """
    Normalized image metadata for a single message.

    Attributes:
        exists: Whether the message carries resolved image metadata.
        media_id: The image's media_id, or None if not available.
        width: The image width in pixels, or None if not available.
        height: The image height in pixels, or None if not available.
        file_size_bytes: The image file size in bytes, or None if not
            available.
        mime_type: The image MIME type, or None if not available.
    """

    exists: bool
    media_id: str | None
    width: int | None
    height: int | None
    file_size_bytes: int | None
    mime_type: str | None


@dataclass
class VoiceMedia:
    """
    Normalized voice-note metadata for a single message.

    Attributes:
        exists: Whether the message carries resolved voice-note
            metadata.
        media_id: The voice note's media_id, or None if not available.
        duration_seconds: The voice note duration in seconds, or None
            if not available.
        file_size_bytes: The voice note file size in bytes, or None if
            not available.
        mime_type: The voice note MIME type, or None if not available.
    """

    exists: bool
    media_id: str | None
    duration_seconds: int | None
    file_size_bytes: int | None
    mime_type: str | None


@dataclass
class MediaSummary:
    """
    Lightweight, directly-observable facts about a message's media.

    Attributes:
        has_media: Whether the message has an image or a voice note.
        has_image: Whether the message has a resolved image.
        has_voice_note: Whether the message has a resolved voice note.
        media_type: "image", "voice", "mixed", or None.
        media_count: The number of resolved media items (0, 1, or 2).
        total_size_bytes: Sum of available file sizes across image and
            voice note metadata.
    """

    has_media: bool
    has_image: bool
    has_voice_note: bool
    media_type: str | None
    media_count: int
    total_size_bytes: int


@dataclass
class ProcessedMedia:
    """
    Complete media processing output for a single message.

    Attributes:
        image: Normalized image metadata.
        voice_note: Normalized voice-note metadata.
        summary: Directly-observable summary facts.
    """

    image: ImageMedia
    voice_note: VoiceMedia
    summary: MediaSummary


class MediaProcessor:
    """
    Normalizes media metadata already resolved by ContextBuilder into
    structured dataclasses.

    This class performs pure normalization over MessageContext.image
    and MessageContext.voice_note. It does not access the Dataset,
    perform lookups, read files from disk, inspect media content, or
    perform any reasoning, classification, or scoring.
    """

    def process(self, context: MessageContext) -> ProcessedMedia:
        """
        Process the media metadata attached to a message context.

        Args:
            context: The MessageContext produced by ContextBuilder.

        Returns:
            ProcessedMedia: Normalized image and voice metadata plus a
                directly-observable summary.
        """
        image = self._process_image(context)
        voice_note = self._process_voice_note(context)
        summary = self._build_summary(image, voice_note)

        return ProcessedMedia(
            image=image,
            voice_note=voice_note,
            summary=summary,
        )

    def _process_image(self, context: MessageContext) -> ImageMedia:
        """
        Normalize the message's image metadata, if present.

        Args:
            context: The MessageContext holding resolved image
                metadata.

        Returns:
            ImageMedia: Normalized image metadata, with exists=False
                and all other fields None if no image metadata is
                present.
        """
        image_record = context.image

        if image_record is None:
            return ImageMedia(
                exists=False,
                media_id=None,
                width=None,
                height=None,
                file_size_bytes=None,
                mime_type=None,
            )

        return ImageMedia(
            exists=True,
            media_id=self._to_str(image_record.get("media_id")),
            width=self._to_int(image_record.get("width")),
            height=self._to_int(image_record.get("height")),
            file_size_bytes=self._to_int(image_record.get("file_size_bytes")),
            mime_type=self._to_str(image_record.get("mime_type")),
        )

    def _process_voice_note(self, context: MessageContext) -> VoiceMedia:
        """
        Normalize the message's voice-note metadata, if present.

        Args:
            context: The MessageContext holding resolved voice-note
                metadata.

        Returns:
            VoiceMedia: Normalized voice-note metadata, with
                exists=False and all other fields None if no
                voice-note metadata is present.
        """
        voice_record = context.voice_note

        if voice_record is None:
            return VoiceMedia(
                exists=False,
                media_id=None,
                duration_seconds=None,
                file_size_bytes=None,
                mime_type=None,
            )

        return VoiceMedia(
            exists=True,
            media_id=self._to_str(voice_record.get("media_id")),
            duration_seconds=self._to_int(voice_record.get("duration_seconds")),
            file_size_bytes=self._to_int(voice_record.get("file_size_bytes")),
            mime_type=self._to_str(voice_record.get("mime_type")),
        )

    def _build_summary(
        self, image: ImageMedia, voice_note: VoiceMedia
    ) -> MediaSummary:
        """
        Build a lightweight, directly-observable summary from
        normalized image and voice-note metadata.

        Args:
            image: The normalized image metadata.
            voice_note: The normalized voice-note metadata.

        Returns:
            MediaSummary: Directly observable media facts. No
                reasoning, importance, or prediction is applied.
        """
        has_image = image.exists
        has_voice_note = voice_note.exists
        has_media = has_image or has_voice_note

        media_type = self._resolve_media_type(has_image, has_voice_note)
        media_count = int(has_image) + int(has_voice_note)
        total_size_bytes = self._sum_file_sizes(image, voice_note)

        return MediaSummary(
            has_media=has_media,
            has_image=has_image,
            has_voice_note=has_voice_note,
            media_type=media_type,
            media_count=media_count,
            total_size_bytes=total_size_bytes,
        )

    @staticmethod
    def _resolve_media_type(has_image: bool, has_voice_note: bool) -> str | None:
        """
        Resolve the media_type label from directly observable presence
        flags.

        Args:
            has_image: Whether the message has a resolved image.
            has_voice_note: Whether the message has a resolved voice
                note.

        Returns:
            str | None: "image", "voice", "mixed", or None.
        """
        if has_image and has_voice_note:
            return "mixed"

        if has_image:
            return "image"

        if has_voice_note:
            return "voice"

        return None

    @staticmethod
    def _sum_file_sizes(image: ImageMedia, voice_note: VoiceMedia) -> int:
        """
        Sum the available file sizes across image and voice-note
        metadata.

        Args:
            image: The normalized image metadata.
            voice_note: The normalized voice-note metadata.

        Returns:
            int: The total size in bytes. Missing sizes contribute 0.
        """
        image_size = image.file_size_bytes or 0
        voice_size = voice_note.file_size_bytes or 0

        return image_size + voice_size

    # ------------------------------------------------------------------
    # Shared low-level helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _has_value(value: Any) -> bool:
        """
        Determine whether a raw value should be treated as present
        (i.e. not None/NaN/empty-string).

        Args:
            value: The raw value to check.

        Returns:
            bool: True if the value is present, False otherwise.
        """
        if value is None:
            return False

        if pd.isna(value):
            return False

        if isinstance(value, str) and value.strip() == "":
            return False

        return True

    @classmethod
    def _to_int(cls, value: Any) -> int | None:
        """
        Convert a raw value into an int, if possible.

        Args:
            value: The raw value to convert.

        Returns:
            int | None: The converted integer, or None if the value is
                missing or not convertible.
        """
        if not cls._has_value(value):
            return None

        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None

    @classmethod
    def _to_str(cls, value: Any) -> str | None:
        """
        Convert a raw value into a string, if possible.

        Args:
            value: The raw value to convert.

        Returns:
            str | None: The converted string, or None if the value is
                missing.
        """
        if not cls._has_value(value):
            return None

        return str(value)