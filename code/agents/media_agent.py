"""
Media Agent

Unified agent for all media processing (images and voice notes).
Provides a consistent interface for analyzing any media type and
returns standardized MediaAnalysisResult objects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from code.agents.image_agent import ImageAgent
from code.agents.voice_agent import VoiceAgent
from code.config import get_config
from code.media.models import (
    DetectedEntity,
    DetectedLanguage,
    ImageAnalysisResult,
    MediaAnalysisResult,
    MediaContentType,
    VoiceAnalysisResult,
)
from code.utils.logging import LogContext, get_logger, log_operation

logger = get_logger("media_agent")

# Supported media extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}
AUDIO_EXTENSIONS = {".m4a", ".mp3", ".wav", ".ogg", ".opus", ".aac", ".flac"}


class MediaAgent:
    """
    Unified agent for processing all media types.

    This agent provides a single entry point for analyzing images and
    voice notes, returning consistent MediaAnalysisResult objects
    regardless of the input media type.

    Features:
    - Automatic media type detection
    - Unified output format
    - Batch processing
    - Result caching
    - Aggregated statistics
    """

    def __init__(
        self,
        image_agent: ImageAgent | None = None,
        voice_agent: VoiceAgent | None = None,
        enable_cache: bool = True,
    ):
        """
        Initialize the Media Agent.

        Args:
            image_agent: Custom image agent (creates default if None)
            voice_agent: Custom voice agent (creates default if None)
            enable_cache: Whether to enable result caching
        """
        self._image_agent = image_agent or ImageAgent(enable_cache=enable_cache)
        self._voice_agent = voice_agent or VoiceAgent(enable_cache=enable_cache)
        self._config = get_config()

        logger.info(
            "Media Agent initialized",
            context=LogContext(
                "media_agent",
                "init",
                extra={
                    "enable_cache": enable_cache,
                    "image_path": str(self._image_agent.media_path),
                    "audio_path": str(self._voice_agent.media_path),
                },
            ),
        )

    @property
    def image_agent(self) -> ImageAgent:
        """Get the underlying image agent."""
        return self._image_agent

    @property
    def voice_agent(self) -> VoiceAgent:
        """Get the underlying voice agent."""
        return self._voice_agent

    def analyze(
        self,
        media_path: Path | str,
        media_id: str = "",
        media_type: str | None = None,
    ) -> MediaAnalysisResult:
        """
        Analyze any media file and return a unified result.

        Args:
            media_path: Path to the media file
            media_id: Optional identifier for the media
            media_type: Optional type hint ('image' or 'voice')

        Returns:
            MediaAnalysisResult with unified format:
            {
                media_type: str,
                extracted_text: str,
                summary: str,
                detected_entities: list[DetectedEntity],
                language: DetectedLanguage,
                urgency_score: float,
                scam_score: float,
                confidence: float
            }
        """
        with log_operation(logger, "media_agent", "analyze"):
            path = Path(media_path) if isinstance(media_path, str) else media_path
            detected_type = media_type or self._detect_media_type(path)

            if detected_type == "image":
                return self._analyze_image(path, media_id)
            elif detected_type == "voice":
                return self._analyze_voice(path, media_id)
            else:
                logger.warning(f"Unknown media type for {path}")
                return MediaAnalysisResult.create_error(
                    media_id=media_id or path.stem,
                    media_type="unknown",
                    error=f"Unsupported media type for file: {path.suffix}",
                )

    def analyze_image(
        self,
        image_path: Path | str,
        image_id: str = "",
    ) -> MediaAnalysisResult:
        """
        Analyze an image file.

        Args:
            image_path: Path to the image file
            image_id: Optional identifier

        Returns:
            MediaAnalysisResult
        """
        return self.analyze(image_path, image_id, media_type="image")

    def analyze_voice(
        self,
        audio_path: Path | str,
        voice_note_id: str = "",
    ) -> MediaAnalysisResult:
        """
        Analyze a voice note file.

        Args:
            audio_path: Path to the audio file
            voice_note_id: Optional identifier

        Returns:
            MediaAnalysisResult
        """
        return self.analyze(audio_path, voice_note_id, media_type="voice")

    def analyze_by_filename(
        self,
        filename: str,
        media_id: str = "",
    ) -> MediaAnalysisResult:
        """
        Analyze a media file by its filename.

        Automatically determines if it's an image or voice note based
        on the file extension and looks in the appropriate directory.

        Args:
            filename: Name of the media file
            media_id: Optional identifier

        Returns:
            MediaAnalysisResult
        """
        path = Path(filename)
        media_type = self._detect_media_type(path)

        if media_type == "image":
            full_path = self._image_agent.media_path / filename
        elif media_type == "voice":
            full_path = self._voice_agent.media_path / filename
        else:
            # Try both directories
            img_path = self._image_agent.media_path / filename
            audio_path = self._voice_agent.media_path / filename

            if img_path.exists():
                full_path = img_path
                media_type = "image"
            elif audio_path.exists():
                full_path = audio_path
                media_type = "voice"
            else:
                return MediaAnalysisResult.create_error(
                    media_id=media_id or filename,
                    media_type="unknown",
                    error=f"File not found: {filename}",
                )

        return self.analyze(full_path, media_id or filename, media_type)

    def batch_analyze(
        self,
        media_paths: list[Path | str],
    ) -> list[MediaAnalysisResult]:
        """
        Analyze multiple media files.

        Args:
            media_paths: List of paths to media files

        Returns:
            List of MediaAnalysisResult objects
        """
        results = []
        for path in media_paths:
            try:
                result = self.analyze(path)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to analyze media {path}: {e}")
                results.append(
                    MediaAnalysisResult.create_error(
                        media_id=str(path),
                        media_type="unknown",
                        error=str(e),
                    )
                )
        return results

    def get_raw_image_result(
        self,
        image_path: Path | str,
        image_id: str = "",
    ) -> ImageAnalysisResult:
        """
        Get the raw ImageAnalysisResult (not unified).

        Useful when you need image-specific fields like QR code content.

        Args:
            image_path: Path to the image file
            image_id: Optional identifier

        Returns:
            ImageAnalysisResult with full image-specific details
        """
        return self._image_agent.analyze(image_path, image_id)

    def get_raw_voice_result(
        self,
        audio_path: Path | str,
        voice_note_id: str = "",
    ) -> VoiceAnalysisResult:
        """
        Get the raw VoiceAnalysisResult (not unified).

        Useful when you need voice-specific fields like duration.

        Args:
            audio_path: Path to the audio file
            voice_note_id: Optional identifier

        Returns:
            VoiceAnalysisResult with full voice-specific details
        """
        return self._voice_agent.analyze(audio_path, voice_note_id)

    def is_suspicious(self, media_path: Path | str) -> bool:
        """
        Quick check if any media appears suspicious.

        Args:
            media_path: Path to the media file

        Returns:
            True if the media has suspicious indicators
        """
        result = self.analyze(media_path)
        return result.is_suspicious

    def extract_text(self, media_path: Path | str) -> str:
        """
        Extract text from any media file.

        Args:
            media_path: Path to the media file

        Returns:
            Extracted/transcribed text
        """
        result = self.analyze(media_path)
        return result.extracted_text

    def get_entities(self, media_path: Path | str) -> list[DetectedEntity]:
        """
        Extract all entities from a media file.

        Args:
            media_path: Path to the media file

        Returns:
            List of detected entities
        """
        result = self.analyze(media_path)
        return result.detected_entities

    def get_scam_score(self, media_path: Path | str) -> float:
        """
        Get the scam probability score for a media file.

        Args:
            media_path: Path to the media file

        Returns:
            Scam score between 0.0 and 1.0
        """
        result = self.analyze(media_path)
        return result.scam_score

    def _analyze_image(
        self,
        image_path: Path,
        image_id: str,
    ) -> MediaAnalysisResult:
        """Analyze image and convert to unified result."""
        image_result = self._image_agent.analyze(image_path, image_id)
        result = MediaAnalysisResult.from_image_result(image_result)

        logger.debug(
            f"Image analyzed: {result.media_id}",
            context=LogContext(
                "media_agent",
                "analyze_image",
                extra={
                    "content_type": result.content_classification.primary_type.value,
                    "scam_score": result.scam_score,
                    "entity_count": len(result.detected_entities),
                },
            ),
        )

        return result

    def _analyze_voice(
        self,
        audio_path: Path,
        voice_note_id: str,
    ) -> MediaAnalysisResult:
        """Analyze voice note and convert to unified result."""
        voice_result = self._voice_agent.analyze(audio_path, voice_note_id)
        result = MediaAnalysisResult.from_voice_result(voice_result)

        logger.debug(
            f"Voice note analyzed: {result.media_id}",
            context=LogContext(
                "media_agent",
                "analyze_voice",
                extra={
                    "language": result.language.value,
                    "content_type": result.content_classification.primary_type.value,
                    "scam_score": result.scam_score,
                },
            ),
        )

        return result

    def _detect_media_type(self, path: Path) -> str:
        """Detect media type from file extension."""
        suffix = path.suffix.lower()

        if suffix in IMAGE_EXTENSIONS:
            return "image"
        elif suffix in AUDIO_EXTENSIONS:
            return "voice"
        else:
            return "unknown"

    def clear_cache(self) -> None:
        """Clear all processor caches."""
        self._image_agent.clear_cache()
        self._voice_agent.clear_cache()
        logger.info("Media agent caches cleared")

    def get_statistics(self) -> dict:
        """
        Get processing statistics.

        Returns:
            Dictionary with processing stats
        """
        return {
            "image_agent": {
                "media_path": str(self._image_agent.media_path),
            },
            "voice_agent": {
                "media_path": str(self._voice_agent.media_path),
            },
        }


# Module-level singleton
_default_agent: Optional[MediaAgent] = None


def get_media_agent() -> MediaAgent:
    """Get the default MediaAgent singleton."""
    global _default_agent
    if _default_agent is None:
        _default_agent = MediaAgent()
    return _default_agent


def analyze_media(
    media_path: Path | str,
    media_id: str = "",
    media_type: str | None = None,
) -> MediaAnalysisResult:
    """
    Convenience function to analyze any media file.

    Args:
        media_path: Path to the media file
        media_id: Optional identifier
        media_type: Optional type hint ('image' or 'voice')

    Returns:
        MediaAnalysisResult
    """
    return get_media_agent().analyze(media_path, media_id, media_type)
