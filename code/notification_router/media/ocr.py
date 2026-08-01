"""OpenCV preprocessing and deterministic Tesseract OCR."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from notification_router.config import Settings
from notification_router.media.cache import MediaCache

OCR_VERSION = "ocr-v1-psm6-11-eng"


@dataclass(frozen=True, slots=True)
class OcrResult:
    """Text and quality metadata extracted from one image."""

    text: str
    confidence: float
    word_count: int
    status: str
    error: str
    cache_key: str
    cache_hit: bool

    @classmethod
    def from_payload(cls, payload: dict[str, Any], *, cache_hit: bool) -> OcrResult:
        return cls(
            text=str(payload.get("text", "")),
            confidence=float(payload.get("confidence", 0.0)),
            word_count=int(payload.get("word_count", 0)),
            status=str(payload.get("status", "error")),
            error=str(payload.get("error", "")),
            cache_key=str(payload.get("cache_key", "")),
            cache_hit=cache_hit,
        )

    def cache_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("cache_hit")
        return payload


def _prepared_images(image: np.ndarray) -> tuple[tuple[str, np.ndarray, int], ...]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.shape[1] < 1600:
        scale = 1600 / gray.shape[1]
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.fastNlMeansDenoising(gray, None, 8, 7, 21)
    threshold = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        11,
    )
    return (
        ("gray", gray, 6),
        ("sparse", gray, 11),
        ("threshold", threshold, 6),
    )


def _read_variant(image: np.ndarray, psm: int) -> tuple[str, float, int]:
    data = pytesseract.image_to_data(
        image,
        lang="eng",
        config=f"--oem 3 --psm {psm}",
        output_type=Output.DICT,
    )
    words: list[str] = []
    confidences: list[float] = []
    for raw_text, raw_confidence in zip(data["text"], data["conf"], strict=True):
        token = str(raw_text).strip()
        try:
            confidence = float(raw_confidence)
        except (TypeError, ValueError):
            confidence = -1.0
        if token and confidence >= 0:
            words.append(token)
            confidences.append(confidence)
    mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return " ".join(words), round(mean_confidence / 100, 4), len(words)


class TesseractOcrExtractor:
    """Extract image text once and reuse it by content hash."""

    def __init__(self, settings: Settings, cache: MediaCache | None = None) -> None:
        self.settings = settings
        self.cache = cache or MediaCache(settings.cache_dir / "media")
        self.namespace = OCR_VERSION

    def extract(self, path: Path) -> OcrResult:
        """Extract OCR text, returning an explicit error result on failure."""
        lookup = self.cache.lookup(path, self.namespace)
        if lookup.payload is not None:
            return OcrResult.from_payload(lookup.payload, cache_hit=True)

        if self.settings.tesseract_cmd is None:
            result = OcrResult(
                text="",
                confidence=0.0,
                word_count=0,
                status="error",
                error="Tesseract executable was not found",
                cache_key=lookup.key,
                cache_hit=False,
            )
            self.cache.store(self.namespace, lookup.key, result.cache_payload())
            return result

        try:
            pytesseract.pytesseract.tesseract_cmd = str(self.settings.tesseract_cmd)
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("OpenCV could not decode the image")
            candidates = [
                _read_variant(prepared, psm)
                for _, prepared, psm in _prepared_images(image)
            ]
            text, confidence, word_count = max(
                candidates,
                key=lambda candidate: (
                    candidate[1] * min(candidate[2], 30),
                    candidate[2],
                    len(candidate[0]),
                ),
            )
            result = OcrResult(
                text=text,
                confidence=confidence,
                word_count=word_count,
                status="ok" if text else "empty",
                error="",
                cache_key=lookup.key,
                cache_hit=False,
            )
        except Exception as exc:  # extraction failures must remain row-local
            result = OcrResult(
                text="",
                confidence=0.0,
                word_count=0,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                cache_key=lookup.key,
                cache_hit=False,
            )
        self.cache.store(self.namespace, lookup.key, result.cache_payload())
        return result
