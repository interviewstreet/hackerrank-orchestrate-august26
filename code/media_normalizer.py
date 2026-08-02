"""Convert text, image, and voice messages into a common text representation.

This module is the modality boundary. Downstream routing code receives an ordinary
``MessageRecord`` whose ``message_text`` contains either the original text or the
provider's description/transcript. Provider failures remain explicit in a separate
normalization trace instead of being hidden from the decision pipeline.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Protocol

from media_cache import JsonMediaCache, media_cache_key
from schemas import DatasetBundle, MessageRecord


class MediaNormalizationError(RuntimeError):
    """Raised when required media cannot be normalized safely."""


@dataclass(frozen=True)
class ProviderOutput:
    """Provider-independent representation of extracted media content."""

    text: str
    quality: float
    method: str
    model: str | None = None
    details: dict[str, Any] | None = None

    def to_cache_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_cache_dict(cls, payload: dict[str, Any]) -> "ProviderOutput":
        return cls(
            text=str(payload.get("text") or ""),
            quality=float(payload.get("quality") or 0.0),
            method=str(payload.get("method") or "cached"),
            model=(str(payload["model"]) if payload.get("model") else None),
            details=(dict(payload["details"]) if isinstance(payload.get("details"), dict) else None),
        )


class MediaProvider(Protocol):
    """Interface implemented by an external or local multimodal provider."""

    def describe_image(self, path: Path) -> ProviderOutput: ...

    def transcribe_audio(self, path: Path) -> ProviderOutput: ...


@dataclass(frozen=True)
class NormalizedContent:
    """Auditable record of how one message was normalized."""

    message_id: str
    media_type: str | None
    media_id: str | None
    original_text: str
    normalized_text: str
    status: str
    extraction_method: str
    extraction_quality: float
    cache_hit: bool = False
    model: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NormalizationResult:
    """The message used by routing plus the trace explaining how it was produced."""

    message: MessageRecord
    content: NormalizedContent


def _media_path(bundle: DatasetBundle, message: MessageRecord) -> Path:
    if message.media_type == "image" and message.media_id:
        try:
            return bundle.images[message.media_id]
        except KeyError as exc:
            raise MediaNormalizationError(f"Unknown image ID: {message.media_id}") from exc
    if message.media_type == "voice" and message.media_id:
        try:
            return bundle.voice_notes[message.media_id]
        except KeyError as exc:
            raise MediaNormalizationError(f"Unknown voice-note ID: {message.media_id}") from exc
    raise MediaNormalizationError(
        f"Message {message.message_id} has incomplete media metadata: "
        f"type={message.media_type!r}, id={message.media_id!r}"
    )


def _combine_text(message: MessageRecord, extracted_text: str) -> str:
    """Keep sender text and media content distinct while making both searchable."""

    original = message.message_text.strip()
    extracted = extracted_text.strip()
    if original and extracted:
        label = "Image content" if message.media_type == "image" else "Voice transcript"
        return f"{original}\n\n[{label}]\n{extracted}"
    return original or extracted


def normalize_message(
    bundle: DatasetBundle,
    message: MessageRecord,
    *,
    provider: MediaProvider | None,
    cache: JsonMediaCache | None = None,
    refresh_cache: bool = False,
    required: bool = False,
) -> NormalizationResult:
    """Normalize one message and preserve a safe fallback when extraction is optional."""

    if not message.media_type:
        content = NormalizedContent(
            message_id=message.message_id,
            media_type=None,
            media_id=None,
            original_text=message.message_text,
            normalized_text=message.message_text,
            status="text_only",
            extraction_method="original_text",
            extraction_quality=1.0,
        )
        return NormalizationResult(message=message, content=content)

    path = _media_path(bundle, message)
    key = media_cache_key(message.media_type, message.media_id or "", path)
    output: ProviderOutput | None = None
    cache_hit = False

    # Cached results are checked before provider availability. This allows a submission
    # to be rerun deterministically after the one-time extraction step has completed.
    if cache is not None and not refresh_cache:
        cached = cache.get(key)
        if cached is not None:
            output = ProviderOutput.from_cache_dict(cached)
            cache_hit = True

    error: str | None = None
    if output is None and provider is not None:
        try:
            if message.media_type == "image":
                output = provider.describe_image(path)
            elif message.media_type == "voice":
                output = provider.transcribe_audio(path)
            else:
                raise MediaNormalizationError(f"Unsupported media type: {message.media_type}")
            if not output.text.strip():
                raise MediaNormalizationError("Provider returned blank normalized content")
            if cache is not None:
                cache.set(key, output.to_cache_dict())
        except Exception as exc:  # noqa: BLE001 - provider failures become explicit trace data.
            error = f"{type(exc).__name__}: {exc}"
            output = None

    if output is None:
        if required:
            detail = error or "no media provider or cached normalization was available"
            raise MediaNormalizationError(
                f"Could not normalize {message.message_id} ({message.media_type}): {detail}"
            )
        # Image messages often contain a useful sender caption. Preserve that text and
        # lower confidence later rather than crashing or inventing unseen media content.
        fallback_quality = 0.35 if message.message_text.strip() else 0.0
        content = NormalizedContent(
            message_id=message.message_id,
            media_type=message.media_type,
            media_id=message.media_id,
            original_text=message.message_text,
            normalized_text=message.message_text,
            status="failed" if error else "unavailable",
            extraction_method="caption_fallback" if message.message_text.strip() else "empty_fallback",
            extraction_quality=fallback_quality,
            error=error,
        )
        return NormalizationResult(message=message, content=content)

    normalized_text = _combine_text(message, output.text)
    normalized_message = replace(message, message_text=normalized_text)
    content = NormalizedContent(
        message_id=message.message_id,
        media_type=message.media_type,
        media_id=message.media_id,
        original_text=message.message_text,
        normalized_text=normalized_text,
        status="cached" if cache_hit else "normalized",
        extraction_method=output.method,
        extraction_quality=max(0.0, min(1.0, output.quality)),
        cache_hit=cache_hit,
        model=output.model,
    )
    return NormalizationResult(message=normalized_message, content=content)


def normalize_messages(
    bundle: DatasetBundle,
    messages: Iterable[MessageRecord],
    *,
    provider: MediaProvider | None,
    cache: JsonMediaCache | None = None,
    refresh_cache: bool = False,
    required: bool = False,
) -> list[NormalizationResult]:
    results = [
        normalize_message(
            bundle,
            message,
            provider=provider,
            cache=cache,
            refresh_cache=refresh_cache,
            required=required,
        )
        for message in messages
    ]
    if cache is not None:
        cache.flush()
    return results


def write_normalization_traces(
    path: str | Path,
    results: Iterable[NormalizationResult],
) -> None:
    """Write one JSON object per message for inspection and failure analysis."""

    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for result in results:
            handle.write(json.dumps(result.content.to_dict(), ensure_ascii=False, sort_keys=True))
            handle.write("\n")
