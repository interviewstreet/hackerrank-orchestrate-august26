"""
Voice Agent

Agent wrapper for voice note processing that provides a high-level interface
for analyzing audio files in the context of the message notification system.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from code.config import get_config
from code.media.models import MediaAnalysisResult, VoiceAnalysisResult
from code.media.voice_processor import VoiceProcessor
from code.utils.logging import LogContext, get_logger, log_operation

logger = get_logger("voice_agent")


class VoiceAgent:
    """
    Agent for processing and analyzing voice notes.

    Provides a high-level interface for voice analysis including:
    - Speech-to-text transcription
    - Language detection (English, Hindi, Hinglish)
    - Content classification
    - Scam detection
    - Urgency assessment
    - Entity extraction
    """

    def __init__(
        self,
        voice_processor: VoiceProcessor | None = None,
        enable_cache: bool = True,
    ):
        """
        Initialize the Voice Agent.

        Args:
            voice_processor: Custom voice processor (uses default if None)
            enable_cache: Whether to enable result caching
        """
        config = get_config()
        self._processor = voice_processor or VoiceProcessor(
            enable_cache=enable_cache
        )
        self._media_path = config.paths.media_audio_dir
        logger.info(
            "Voice Agent initialized",
            context=LogContext(
                "voice_agent",
                "init",
                extra={"media_path": str(self._media_path)},
            ),
        )

    @property
    def media_path(self) -> Path:
        """Get the base path for audio files."""
        return self._media_path

    def analyze(
        self,
        audio_path: Path | str,
        voice_note_id: str = "",
    ) -> VoiceAnalysisResult:
        """
        Analyze a voice note file.

        Args:
            audio_path: Path to the audio file (absolute or relative to media_path)
            voice_note_id: Optional identifier for the voice note

        Returns:
            VoiceAnalysisResult with complete analysis
        """
        with log_operation(logger, "voice_agent", "analyze"):
            # Resolve path
            path = self._resolve_path(audio_path)

            if not path.exists():
                logger.error(f"Audio file not found: {path}")
                return VoiceAnalysisResult(
                    voice_note_id=voice_note_id or path.stem,
                    file_path=str(path),
                    summary=f"Error: Audio file not found at {path}",
                )

            # Process the voice note
            result = self._processor.process(path, voice_note_id)

            logger.debug(
                f"Voice analysis complete: {result.voice_note_id}",
                context=LogContext(
                    "voice_agent",
                    "analyze",
                    extra={
                        "has_speech": result.transcription.has_speech,
                        "language": result.transcription.language.value,
                        "duration_seconds": result.transcription.duration_seconds,
                        "content_type": result.content_classification.primary_type.value,
                        "scam_score": result.scam_score,
                        "from_cache": result.from_cache,
                    },
                ),
            )

            return result

    def analyze_by_filename(
        self,
        filename: str,
        voice_note_id: str = "",
    ) -> VoiceAnalysisResult:
        """
        Analyze a voice note by its filename in the media/audio directory.

        Args:
            filename: Name of the audio file (e.g., "voice_001.m4a")
            voice_note_id: Optional identifier for the voice note

        Returns:
            VoiceAnalysisResult with complete analysis
        """
        path = self._media_path / filename
        return self.analyze(path, voice_note_id or filename)

    def get_unified_result(
        self,
        audio_path: Path | str,
        voice_note_id: str = "",
    ) -> MediaAnalysisResult:
        """
        Get a unified MediaAnalysisResult for a voice note.

        This provides a consistent interface compatible with the MediaAgent.

        Args:
            audio_path: Path to the audio file
            voice_note_id: Optional identifier for the voice note

        Returns:
            MediaAnalysisResult with unified format
        """
        voice_result = self.analyze(audio_path, voice_note_id)
        return MediaAnalysisResult.from_voice_result(voice_result)

    def batch_analyze(
        self,
        audio_paths: list[Path | str],
    ) -> list[VoiceAnalysisResult]:
        """
        Analyze multiple voice notes.

        Args:
            audio_paths: List of paths to audio files

        Returns:
            List of VoiceAnalysisResult objects
        """
        results = []
        for path in audio_paths:
            try:
                result = self.analyze(path)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to analyze voice note {path}: {e}")
                results.append(
                    VoiceAnalysisResult(
                        voice_note_id=str(path),
                        file_path=str(path),
                        summary=f"Error: {e}",
                    )
                )
        return results

    def is_suspicious(self, audio_path: Path | str) -> bool:
        """
        Quick check if a voice note appears suspicious.

        Args:
            audio_path: Path to the audio file

        Returns:
            True if the voice note has suspicious indicators
        """
        result = self.analyze(audio_path)
        return result.is_suspicious

    def transcribe(self, audio_path: Path | str) -> str:
        """
        Transcribe a voice note to text.

        Args:
            audio_path: Path to the audio file

        Returns:
            Transcribed and cleaned text
        """
        result = self.analyze(audio_path)
        return result.extracted_text

    def get_duration(self, audio_path: Path | str) -> float:
        """
        Get the duration of a voice note in seconds.

        Args:
            audio_path: Path to the audio file

        Returns:
            Duration in seconds
        """
        result = self.analyze(audio_path)
        return result.transcription.duration_seconds

    def _resolve_path(self, audio_path: Path | str) -> Path:
        """Resolve audio path to absolute path."""
        path = Path(audio_path) if isinstance(audio_path, str) else audio_path

        if path.is_absolute():
            return path

        # Try relative to media path
        full_path = self._media_path / path
        if full_path.exists():
            return full_path

        # Return as-is if neither works
        return path

    def clear_cache(self) -> None:
        """Clear the processor cache."""
        self._processor.clear_cache()
        logger.info("Voice agent cache cleared")


# Module-level singleton
_default_agent: Optional[VoiceAgent] = None


def get_voice_agent() -> VoiceAgent:
    """Get the default VoiceAgent singleton."""
    global _default_agent
    if _default_agent is None:
        _default_agent = VoiceAgent()
    return _default_agent


def analyze_voice_note(
    audio_path: Path | str, voice_note_id: str = ""
) -> VoiceAnalysisResult:
    """
    Convenience function to analyze a voice note.

    Args:
        audio_path: Path to the audio file
        voice_note_id: Optional identifier

    Returns:
        VoiceAnalysisResult
    """
    return get_voice_agent().analyze(audio_path, voice_note_id)
