"""Local multilingual faster-whisper transcription with content caching."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

from notification_router.config import Settings
from notification_router.media.cache import MediaCache

TRANSCRIPTION_VERSION = "asr-v1-beam5-vad"


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    """Transcript and language metadata for one voice note."""

    text: str
    language: str
    language_probability: float
    duration_seconds: float
    status: str
    error: str
    cache_key: str
    cache_hit: bool

    @classmethod
    def from_payload(
        cls, payload: dict[str, Any], *, cache_hit: bool
    ) -> TranscriptionResult:
        return cls(
            text=str(payload.get("text", "")),
            language=str(payload.get("language", "")),
            language_probability=float(payload.get("language_probability", 0.0)),
            duration_seconds=float(payload.get("duration_seconds", 0.0)),
            status=str(payload.get("status", "error")),
            error=str(payload.get("error", "")),
            cache_key=str(payload.get("cache_key", "")),
            cache_hit=cache_hit,
        )

    def cache_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("cache_hit")
        return payload


ModelFactory = Callable[[], Any]


class WhisperTranscriber:
    """Lazily load one Whisper model and cache deterministic transcripts."""

    def __init__(
        self,
        settings: Settings,
        cache: MediaCache | None = None,
        *,
        model_factory: ModelFactory | None = None,
    ) -> None:
        self.settings = settings
        self.cache = cache or MediaCache(settings.cache_dir / "media")
        self.namespace = "-".join(
            (
                TRANSCRIPTION_VERSION,
                settings.whisper_model.replace("/", "_"),
                settings.whisper_device,
                settings.whisper_compute_type,
            )
        )
        self._model_factory = model_factory or self._build_model
        self._model: Any | None = None

    def _build_model(self) -> WhisperModel:
        return WhisperModel(
            self.settings.whisper_model,
            device=self.settings.whisper_device,
            compute_type=self.settings.whisper_compute_type,
            download_root=str(self.settings.cache_dir / "models"),
        )

    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = self._model_factory()
        return self._model

    def extract(self, path: Path) -> TranscriptionResult:
        """Transcribe one voice note and isolate any failure to that row."""
        lookup = self.cache.lookup(path, self.namespace)
        if lookup.payload is not None:
            return TranscriptionResult.from_payload(lookup.payload, cache_hit=True)

        try:
            segments, info = self.model.transcribe(
                str(path),
                beam_size=5,
                temperature=0.0,
                vad_filter=True,
                condition_on_previous_text=False,
                word_timestamps=False,
            )
            text = " ".join(
                segment.text.strip() for segment in segments if segment.text.strip()
            )
            result = TranscriptionResult(
                text=text,
                language=str(getattr(info, "language", "")),
                language_probability=round(
                    float(getattr(info, "language_probability", 0.0)), 4
                ),
                duration_seconds=round(float(getattr(info, "duration", 0.0)), 3),
                status="ok" if text else "empty",
                error="",
                cache_key=lookup.key,
                cache_hit=False,
            )
        except Exception as exc:  # extraction failures must remain row-local
            result = TranscriptionResult(
                text="",
                language="",
                language_probability=0.0,
                duration_seconds=0.0,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                cache_key=lookup.key,
                cache_hit=False,
            )
        self.cache.store(self.namespace, lookup.key, result.cache_payload())
        return result
