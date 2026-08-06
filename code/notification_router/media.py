from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from PIL import Image, ImageOps, ImageStat

from notification_router.context import DatasetContext
from notification_router.openai_media import interpret_image
from notification_router.semantic import extract_concepts
from notification_router.transcription import transcribe_audio_result


_OCR_BY_HASH: dict[str, str] = {}


@dataclass(frozen=True)
class MediaContent:
    text: str
    media_type: str
    media_id: str
    status: str
    confidence_cap: float
    duration_seconds: float | None = None
    caption_text: str = ""
    extracted_text: str = ""
    extraction_confidence: float = 0.0
    content_hash: str = ""
    quality_flags: tuple[str, ...] = ()
    detected_concepts: tuple[str, ...] = ()
    suspicious_content: bool = False
    promotional_content: bool = False
    content_conflict: bool = False
    width: int | None = None
    height: int | None = None
    visual_summary: str = ""
    model_provenance: str = ""
    language: str = ""

    @property
    def has_extracted_content(self) -> bool:
        return self.status in {"ocr_extracted", "transcript_extracted"}


def _text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).split())


def _registered_path(
    media_id: Any,
    table: pd.DataFrame,
    id_column: str,
    data_dir: Path,
) -> Path | None:
    if media_id is None or pd.isna(media_id) or table.empty:
        return None
    row = table[table[id_column] == media_id]
    if row.empty:
        return None

    path = (data_dir / str(row.iloc[0]["file_path"])).resolve()
    media_root = (data_dir / "media").resolve()
    if media_root not in path.parents or not path.is_file():
        return None
    return path


@lru_cache(maxsize=128)
def _content_hash(path_value: str, modified_ns: int) -> str:
    del modified_ns
    digest = hashlib.sha256()
    try:
        with Path(path_value).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return ""
    return digest.hexdigest()


def _text_quality(value: str) -> float:
    if not value:
        return 0.0
    words = re.findall(r"[A-Za-z0-9]+", value)
    if not words:
        return 0.0
    useful_words = sum(len(word) >= 3 for word in words)
    useful_ratio = useful_words / len(words)
    volume = min(len(words) / 20, 1.0)
    return round(useful_ratio * 0.6 + volume * 0.4, 3)


def _run_tesseract(
    executable: str,
    path: str,
    page_segmentation_mode: int,
) -> str:
    try:
        result = subprocess.run(
            [
                executable,
                path,
                "stdout",
                "--psm",
                str(page_segmentation_mode),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return _text(result.stdout)[:4000] if result.returncode == 0 else ""


def _preprocessed_image(path_value: str) -> str | None:
    try:
        with Image.open(path_value) as image:
            prepared = ImageOps.autocontrast(ImageOps.grayscale(image))
            if prepared.width < 1200:
                scale = 1200 / prepared.width
                prepared = prepared.resize(
                    (
                        1200,
                        max(1, int(prepared.height * scale)),
                    ),
                    Image.Resampling.LANCZOS,
                )
            temporary = tempfile.NamedTemporaryFile(
                suffix=".png",
                delete=False,
            )
            temporary.close()
            prepared.save(temporary.name)
            return temporary.name
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=128)
def _extract_image_text(path_value: str, content_hash: str) -> str:
    if content_hash and content_hash in _OCR_BY_HASH:
        return _OCR_BY_HASH[content_hash]
    executable = shutil.which("tesseract")
    if not executable:
        return ""

    candidates = [_run_tesseract(executable, path_value, 6)]
    prepared_path = _preprocessed_image(path_value)
    if prepared_path:
        try:
            candidates.append(
                _run_tesseract(executable, prepared_path, 11)
            )
        finally:
            Path(prepared_path).unlink(missing_ok=True)
    extracted = max(candidates, key=_text_quality, default="")
    if content_hash:
        _OCR_BY_HASH[content_hash] = extracted
    return extracted


@lru_cache(maxsize=128)
def _image_quality(
    path_value: str,
    content_hash: str,
) -> tuple[int | None, int | None, float, tuple[str, ...]]:
    del content_hash
    flags = []
    try:
        with Image.open(path_value) as image:
            width, height = image.size
            gray = ImageOps.grayscale(image)
            contrast = float(ImageStat.Stat(gray).stddev[0])
    except (OSError, ValueError):
        return None, None, 0.0, ("unreadable",)

    if width < 300 or height < 200:
        flags.append("low_resolution")
    if contrast < 18:
        flags.append("low_contrast")
    if width * height > 12_000_000:
        flags.append("very_large")
    quality = max(0.0, min(1.0, contrast / 64))
    return width, height, round(quality, 3), tuple(flags)


@lru_cache(maxsize=128)
def _audio_duration(path_value: str, content_hash: str) -> float | None:
    del content_hash
    executable = shutil.which("ffprobe")
    if not executable:
        return None
    try:
        result = subprocess.run(
            [
                executable,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                path_value,
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        payload = json.loads(result.stdout)
        return round(float(payload["format"]["duration"]), 2)
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return None
    except subprocess.SubprocessError:
        return None


def _merge_text(caption: str, extracted: str) -> str:
    if not extracted:
        return caption
    if extracted.lower() in caption.lower():
        return caption
    return f"{caption}\n{extracted}".strip()


def _content_signals(
    caption: str,
    extracted: str,
) -> tuple[tuple[str, ...], bool, bool, bool]:
    merged = _merge_text(caption, extracted)
    concepts = tuple(sorted(extract_concepts(merged)))
    lowered = merged.lower()
    suspicious = any(
        phrase in lowered
        for phrase in (
            "otp",
            "login code",
            "password",
            "account blocked",
            "verification required",
        )
    )
    promotional = any(
        phrase in lowered
        for phrase in (
            "offer",
            "sale",
            "discount",
            "limited time",
            "% off",
        )
    )
    caption_concepts = extract_concepts(caption)
    extracted_concepts = extract_concepts(extracted)
    conflict = bool(
        caption_concepts
        and extracted_concepts
        and caption_concepts.isdisjoint(extracted_concepts)
    )
    return concepts, suspicious, promotional, conflict


def _base_content(
    caption: str,
    media_type: str,
    media_id: str,
    status: str,
    confidence_cap: float,
) -> MediaContent:
    return MediaContent(
        text=caption,
        media_type=media_type,
        media_id=media_id,
        status=status,
        confidence_cap=confidence_cap,
        caption_text=caption,
        extraction_confidence=0.4 if caption else 0.0,
        quality_flags=("missing_file",) if status == "missing" else (),
    )


def extract_media_content(
    message: Dict[str, Any],
    context: DatasetContext,
) -> MediaContent:
    caption = _text(message.get("message_text"))
    media_type = _text(message.get("media_type")).lower()
    media_id = _text(message.get("media_id"))
    if media_type not in {"image", "voice"}:
        return MediaContent(
            text=caption,
            media_type="",
            media_id="",
            status="not_media",
            confidence_cap=1.0,
            caption_text=caption,
            extraction_confidence=1.0 if caption else 0.0,
        )

    if media_type == "image":
        path = _registered_path(
            media_id,
            context.images,
            "image_id",
            context.data_dir,
        )
        if path is None:
            return _base_content(
                caption,
                media_type,
                media_id,
                "missing",
                0.7 if caption else 0.55,
            )

        media_hash = _content_hash(str(path), path.stat().st_mtime_ns)
        extracted = _extract_image_text(str(path), media_hash)
        width, height, image_quality, flags = _image_quality(
            str(path),
            media_hash,
        )
        text_quality = _text_quality(extracted)
        visual = interpret_image(str(path), media_hash)
        visual_text = visual.text
        if visual.risk_signals:
            visual_text = _merge_text(
                visual_text,
                "Risk signals: " + ", ".join(visual.risk_signals),
            )
        interpreted_media = _merge_text(extracted, visual_text)
        extraction_confidence = round(
            max(
                text_quality * 0.75 + image_quality * 0.25,
                visual.confidence,
            ),
            3,
        )
        concepts, suspicious, promotional, conflict = _content_signals(
            caption,
            interpreted_media,
        )
        confidence_cap = (
            min(0.9, 0.65 + extraction_confidence * 0.25)
            if interpreted_media
            else (0.75 if caption else 0.55)
        )
        if flags:
            confidence_cap = min(confidence_cap, 0.78)
        if conflict:
            confidence_cap = min(confidence_cap, 0.68)
            flags = (*flags, "caption_ocr_conflict")
        if visual.status == "failed":
            flags = (*flags, "vision_failed")

        return MediaContent(
            text=_merge_text(caption, interpreted_media),
            media_type=media_type,
            media_id=media_id,
            status=(
                "vision_extracted"
                if visual_text
                else "ocr_extracted"
                if extracted
                else "caption_only"
            ),
            confidence_cap=round(confidence_cap, 2),
            caption_text=caption,
            extracted_text=interpreted_media,
            extraction_confidence=extraction_confidence,
            content_hash=media_hash,
            quality_flags=flags,
            detected_concepts=concepts,
            suspicious_content=suspicious,
            promotional_content=promotional,
            content_conflict=conflict,
            width=width,
            height=height,
            visual_summary=visual.text,
            model_provenance=visual.provenance,
        )

    path = _registered_path(
        media_id,
        context.voice_notes,
        "voice_note_id",
        context.data_dir,
    )
    if path is None:
        return _base_content(
            caption,
            media_type,
            media_id,
            "missing",
            0.65 if caption else 0.55,
        )

    media_hash = _content_hash(str(path), path.stat().st_mtime_ns)
    transcription = transcribe_audio_result(str(path), media_hash)
    transcript = transcription.text
    duration = _audio_duration(str(path), media_hash)
    flags = []
    if duration is not None and duration < 1.0:
        flags.append("very_short")
    if duration is not None and duration > 300:
        flags.append("very_long")
    transcript_quality = max(
        _text_quality(transcript),
        transcription.confidence,
    )
    concepts, suspicious, promotional, conflict = _content_signals(
        caption,
        transcript,
    )
    confidence_cap = (
        min(0.88, 0.65 + transcript_quality * 0.2)
        if transcript
        else (0.7 if caption else 0.6)
    )
    if flags:
        confidence_cap = min(confidence_cap, 0.65)
    if conflict:
        confidence_cap = min(confidence_cap, 0.68)
        flags.append("caption_transcript_conflict")

    return MediaContent(
        text=_merge_text(caption, transcript),
        media_type=media_type,
        media_id=media_id,
        status="transcript_extracted" if transcript else "metadata_only",
        confidence_cap=round(confidence_cap, 2),
        duration_seconds=duration,
        caption_text=caption,
        extracted_text=transcript,
        extraction_confidence=transcript_quality,
        content_hash=media_hash,
        quality_flags=tuple(flags),
        detected_concepts=concepts,
        suspicious_content=suspicious,
        promotional_content=promotional,
        content_conflict=conflict,
        model_provenance=transcription.provenance,
        language=transcription.language,
    )
