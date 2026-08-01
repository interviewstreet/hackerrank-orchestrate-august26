"""
Transcription Module

Provides a pluggable interface for Automatic Speech Recognition (ASR).
Supports multiple backends: Whisper or fallback.
"""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from code.media.models import DetectedLanguage, TranscriptionResult
from code.utils.logging import LogContext, get_logger, log_operation

logger = get_logger("transcription")


class TranscriptionBackend(ABC):
    """Abstract base class for transcription backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the backend name."""
        pass

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend is available."""
        pass

    @abstractmethod
    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        """
        Transcribe audio to text.

        Args:
            audio_path: Path to the audio file

        Returns:
            TranscriptionResult with transcript
        """
        pass


class WhisperBackend(TranscriptionBackend):
    """Transcription backend using OpenAI Whisper."""

    def __init__(self, model_size: str = "base"):
        """
        Initialize Whisper backend.

        Args:
            model_size: Whisper model size ('tiny', 'base', 'small', 'medium', 'large')
        """
        self._model_size = model_size
        self._model = None
        self._available: Optional[bool] = None

    @property
    def name(self) -> str:
        return "whisper"

    @property
    def is_available(self) -> bool:
        if self._available is not None:
            return self._available

        try:
            import whisper

            self._model = whisper.load_model(self._model_size)
            self._available = True
            logger.info(f"Whisper model '{self._model_size}' loaded successfully")
        except ImportError:
            self._available = False
            logger.warning("Whisper not installed, backend unavailable")
        except Exception as e:
            self._available = False
            logger.warning(f"Whisper initialization failed: {e}")

        return self._available

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        if not self.is_available:
            return TranscriptionResult(error="Whisper backend not available")

        start_time = time.perf_counter()

        try:
            result = self._model.transcribe(
                str(audio_path),
                language=None,  # Auto-detect
                fp16=False,  # Use FP32 for CPU
            )

            raw_transcript = result.get("text", "")
            detected_lang = result.get("language", "en")

            # Map Whisper language codes to our enum
            language = _map_whisper_language(detected_lang, raw_transcript)

            cleaned = _clean_transcript(raw_transcript)

            # Estimate duration from segments
            segments = result.get("segments", [])
            duration = segments[-1]["end"] if segments else 0.0

            # Calculate average confidence from segments
            if segments:
                confidences = [
                    seg.get("avg_logprob", -1.0) for seg in segments
                    if "avg_logprob" in seg
                ]
                # Convert log probability to confidence (rough approximation)
                avg_logprob = sum(confidences) / len(confidences) if confidences else -1.0
                confidence = min(1.0, max(0.0, 1.0 + avg_logprob / 2.0))
            else:
                confidence = 0.5

            return TranscriptionResult(
                raw_transcript=raw_transcript,
                cleaned_transcript=cleaned,
                confidence=confidence,
                language=language,
                duration_seconds=duration,
                word_count=len(cleaned.split()),
                has_speech=len(cleaned) > 0,
                processing_time_ms=(time.perf_counter() - start_time) * 1000,
            )

        except Exception as e:
            logger.error(f"Whisper transcription failed: {e}")
            return TranscriptionResult(
                error=str(e),
                processing_time_ms=(time.perf_counter() - start_time) * 1000,
            )


class FallbackTranscriptionBackend(TranscriptionBackend):
    """
    Fallback transcription backend that returns empty results.

    Used when no real ASR engine is available.
    """

    @property
    def name(self) -> str:
        return "fallback"

    @property
    def is_available(self) -> bool:
        return True  # Always available as fallback

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        logger.warning(
            f"Using fallback transcription (no ASR) for {audio_path.name}",
            context=LogContext("transcription", "fallback"),
        )

        # Try to get audio duration using mutagen or similar
        duration = _get_audio_duration(audio_path)

        return TranscriptionResult(
            raw_transcript="",
            cleaned_transcript="",
            confidence=0.0,
            duration_seconds=duration,
            has_speech=False,
            error="No ASR backend available - using fallback",
        )


class TranscriptionEngine:
    """
    Main transcription engine with automatic backend selection.

    Tries backends in order of preference until one works.
    """

    def __init__(
        self,
        preferred_backend: str | None = None,
        backends: list[TranscriptionBackend] | None = None,
    ):
        """
        Initialize transcription engine.

        Args:
            preferred_backend: Name of preferred backend ('whisper')
            backends: Custom list of backends to try
        """
        if backends:
            self._backends = backends
        else:
            # Default backend order
            self._backends = [
                WhisperBackend(model_size="base"),
                FallbackTranscriptionBackend(),
            ]

        # Reorder if preferred backend specified
        if preferred_backend:
            self._backends.sort(
                key=lambda b: 0 if b.name == preferred_backend else 1
            )

        self._active_backend: Optional[TranscriptionBackend] = None

    @property
    def active_backend(self) -> TranscriptionBackend:
        """Get the active (available) backend."""
        if self._active_backend is None:
            for backend in self._backends:
                if backend.is_available:
                    self._active_backend = backend
                    logger.info(f"Using transcription backend: {backend.name}")
                    break

            if self._active_backend is None:
                self._active_backend = FallbackTranscriptionBackend()

        return self._active_backend

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        """
        Transcribe audio using the best available backend.

        Args:
            audio_path: Path to the audio file

        Returns:
            TranscriptionResult with transcript
        """
        with log_operation(logger, "transcription", "transcribe"):
            if not audio_path.exists():
                return TranscriptionResult(error=f"Audio file not found: {audio_path}")

            result = self.active_backend.transcribe(audio_path)

            logger.debug(
                f"Transcription completed: {result.word_count} words, "
                f"duration={result.duration_seconds:.1f}s",
                context=LogContext(
                    "transcription",
                    "transcribe",
                    extra={
                        "backend": self.active_backend.name,
                        "has_speech": result.has_speech,
                    },
                ),
            )

            return result


def _clean_transcript(text: str) -> str:
    """Clean and normalize transcript text."""
    if not text:
        return ""

    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove filler words commonly added by Whisper
    fillers = [
        r"\[music\]",
        r"\[applause\]",
        r"\[laughter\]",
        r"\[silence\]",
        r"\[noise\]",
        r"\[inaudible\]",
    ]
    for filler in fillers:
        text = re.sub(filler, "", text, flags=re.IGNORECASE)

    # Strip leading/trailing whitespace
    text = text.strip()

    return text


def _map_whisper_language(whisper_lang: str, text: str) -> DetectedLanguage:
    """Map Whisper language code to our enum with fallback to text analysis."""
    if whisper_lang == "hi":
        return DetectedLanguage.HINDI
    elif whisper_lang == "en":
        # Check if it might be Hinglish
        if _has_hinglish_patterns(text):
            return DetectedLanguage.HINGLISH
        return DetectedLanguage.ENGLISH
    else:
        # For other languages, try to detect from text
        return _detect_language_from_text(text)


def _has_hinglish_patterns(text: str) -> bool:
    """Check if text has Hinglish patterns (Hindi words in Roman script)."""
    # Common Hindi words written in Roman script
    hinglish_words = {
        "kya", "hai", "aap", "aapka", "mera", "tera", "abhi", "jaldi",
        "nahi", "haan", "karo", "batao", "bolo", "dekho", "chalo",
        "accha", "theek", "bahut", "aur", "lekin", "kyunki", "isliye",
        "matlab", "samajh", "pata", "kuch", "kaisa", "kaise", "kitna",
        "wala", "wali", "yaar", "bhai", "didi", "ji", "arre",
    }

    words = set(text.lower().split())
    matches = words.intersection(hinglish_words)
    return len(matches) >= 2


def _detect_language_from_text(text: str) -> DetectedLanguage:
    """Detect language from text patterns."""
    if not text:
        return DetectedLanguage.UNKNOWN

    # Count Devanagari characters (Hindi)
    devanagari_pattern = re.compile(r"[\u0900-\u097F]")
    devanagari_count = len(devanagari_pattern.findall(text))

    if devanagari_count > 5:
        return DetectedLanguage.HINDI

    if _has_hinglish_patterns(text):
        return DetectedLanguage.HINGLISH

    # Count ASCII letters
    ascii_pattern = re.compile(r"[a-zA-Z]")
    if len(ascii_pattern.findall(text)) > 10:
        return DetectedLanguage.ENGLISH

    return DetectedLanguage.UNKNOWN


def _get_audio_duration(audio_path: Path) -> float:
    """Try to get audio duration without transcription."""
    try:
        from mutagen import File as MutagenFile

        audio = MutagenFile(str(audio_path))
        if audio is not None and audio.info is not None:
            return audio.info.length
    except ImportError:
        pass
    except Exception:
        pass

    # Try pydub as fallback
    try:
        from pydub import AudioSegment

        audio = AudioSegment.from_file(str(audio_path))
        return len(audio) / 1000.0  # Convert ms to seconds
    except ImportError:
        pass
    except Exception:
        pass

    return 0.0


# Module-level singleton for convenience
_default_engine: Optional[TranscriptionEngine] = None


def get_transcription_engine() -> TranscriptionEngine:
    """Get the default transcription engine singleton."""
    global _default_engine
    if _default_engine is None:
        _default_engine = TranscriptionEngine()
    return _default_engine


def transcribe_audio(audio_path: Path) -> TranscriptionResult:
    """
    Convenience function to transcribe audio.

    Args:
        audio_path: Path to the audio file

    Returns:
        TranscriptionResult with transcript
    """
    return get_transcription_engine().transcribe(audio_path)
