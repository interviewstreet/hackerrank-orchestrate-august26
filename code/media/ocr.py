"""
OCR Module

Provides a pluggable interface for Optical Character Recognition.
Supports multiple backends: EasyOCR, Tesseract, or fallback.
"""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from code.media.models import DetectedLanguage, OCRResult
from code.utils.logging import LogContext, get_logger, log_operation

logger = get_logger("ocr")


class OCRBackend(ABC):
    """Abstract base class for OCR backends."""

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
    def extract_text(self, image_path: Path) -> OCRResult:
        """
        Extract text from an image.

        Args:
            image_path: Path to the image file

        Returns:
            OCRResult with extracted text
        """
        pass


class EasyOCRBackend(OCRBackend):
    """OCR backend using EasyOCR library."""

    def __init__(self, languages: list[str] | None = None):
        """
        Initialize EasyOCR backend.

        Args:
            languages: List of language codes (default: ['en', 'hi'])
        """
        self._languages = languages or ["en", "hi"]
        self._reader = None
        self._available: Optional[bool] = None

    @property
    def name(self) -> str:
        return "easyocr"

    @property
    def is_available(self) -> bool:
        if self._available is not None:
            return self._available

        try:
            import easyocr

            self._reader = easyocr.Reader(self._languages, gpu=False, verbose=False)
            self._available = True
            logger.info(f"EasyOCR initialized with languages: {self._languages}")
        except ImportError:
            self._available = False
            logger.warning("EasyOCR not installed, backend unavailable")
        except Exception as e:
            self._available = False
            logger.warning(f"EasyOCR initialization failed: {e}")

        return self._available

    def extract_text(self, image_path: Path) -> OCRResult:
        if not self.is_available:
            return OCRResult(error="EasyOCR backend not available")

        start_time = time.perf_counter()

        try:
            results = self._reader.readtext(str(image_path))

            if not results:
                return OCRResult(
                    has_text=False,
                    processing_time_ms=(time.perf_counter() - start_time) * 1000,
                )

            # Extract text and confidence
            texts = []
            confidences = []
            for bbox, text, conf in results:
                texts.append(text)
                confidences.append(conf)

            raw_text = " ".join(texts)
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

            cleaned = _clean_text(raw_text)
            language = _detect_language(cleaned)

            return OCRResult(
                raw_text=raw_text,
                cleaned_text=cleaned,
                confidence=avg_confidence,
                language=language,
                word_count=len(cleaned.split()),
                has_text=len(cleaned) > 0,
                processing_time_ms=(time.perf_counter() - start_time) * 1000,
            )

        except Exception as e:
            logger.error(f"EasyOCR extraction failed: {e}")
            return OCRResult(
                error=str(e),
                processing_time_ms=(time.perf_counter() - start_time) * 1000,
            )


class TesseractBackend(OCRBackend):
    """OCR backend using Tesseract via pytesseract."""

    def __init__(self, lang: str = "eng+hin"):
        """
        Initialize Tesseract backend.

        Args:
            lang: Tesseract language string (default: 'eng+hin')
        """
        self._lang = lang
        self._available: Optional[bool] = None

    @property
    def name(self) -> str:
        return "tesseract"

    @property
    def is_available(self) -> bool:
        if self._available is not None:
            return self._available

        try:
            import pytesseract
            from PIL import Image

            # Try to get tesseract version to verify it's installed
            pytesseract.get_tesseract_version()
            self._available = True
            logger.info("Tesseract OCR initialized")
        except ImportError:
            self._available = False
            logger.warning("pytesseract not installed, backend unavailable")
        except Exception as e:
            self._available = False
            logger.warning(f"Tesseract initialization failed: {e}")

        return self._available

    def extract_text(self, image_path: Path) -> OCRResult:
        if not self.is_available:
            return OCRResult(error="Tesseract backend not available")

        start_time = time.perf_counter()

        try:
            import pytesseract
            from PIL import Image

            image = Image.open(image_path)
            data = pytesseract.image_to_data(
                image, lang=self._lang, output_type=pytesseract.Output.DICT
            )

            # Extract text and confidence
            texts = []
            confidences = []
            for i, text in enumerate(data["text"]):
                conf = data["conf"][i]
                if conf > 0 and text.strip():
                    texts.append(text)
                    confidences.append(conf / 100.0)  # Normalize to 0-1

            raw_text = " ".join(texts)
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

            cleaned = _clean_text(raw_text)
            language = _detect_language(cleaned)

            return OCRResult(
                raw_text=raw_text,
                cleaned_text=cleaned,
                confidence=avg_confidence,
                language=language,
                word_count=len(cleaned.split()),
                has_text=len(cleaned) > 0,
                processing_time_ms=(time.perf_counter() - start_time) * 1000,
            )

        except Exception as e:
            logger.error(f"Tesseract extraction failed: {e}")
            return OCRResult(
                error=str(e),
                processing_time_ms=(time.perf_counter() - start_time) * 1000,
            )


class FallbackOCRBackend(OCRBackend):
    """
    Fallback OCR backend that returns empty results.

    Used when no real OCR engine is available.
    """

    @property
    def name(self) -> str:
        return "fallback"

    @property
    def is_available(self) -> bool:
        return True  # Always available as fallback

    def extract_text(self, image_path: Path) -> OCRResult:
        logger.warning(
            f"Using fallback OCR (no extraction) for {image_path.name}",
            context=LogContext("ocr", "fallback"),
        )
        return OCRResult(
            raw_text="",
            cleaned_text="",
            confidence=0.0,
            has_text=False,
            error="No OCR backend available - using fallback",
        )


class OCREngine:
    """
    Main OCR engine with automatic backend selection.

    Tries backends in order of preference until one works.
    """

    def __init__(
        self,
        preferred_backend: str | None = None,
        backends: list[OCRBackend] | None = None,
    ):
        """
        Initialize OCR engine.

        Args:
            preferred_backend: Name of preferred backend ('easyocr', 'tesseract')
            backends: Custom list of backends to try
        """
        if backends:
            self._backends = backends
        else:
            # Default backend order
            self._backends = [
                EasyOCRBackend(),
                TesseractBackend(),
                FallbackOCRBackend(),
            ]

        # Reorder if preferred backend specified
        if preferred_backend:
            self._backends.sort(
                key=lambda b: 0 if b.name == preferred_backend else 1
            )

        self._active_backend: Optional[OCRBackend] = None

    @property
    def active_backend(self) -> OCRBackend:
        """Get the active (available) backend."""
        if self._active_backend is None:
            for backend in self._backends:
                if backend.is_available:
                    self._active_backend = backend
                    logger.info(f"Using OCR backend: {backend.name}")
                    break

            if self._active_backend is None:
                self._active_backend = FallbackOCRBackend()

        return self._active_backend

    def extract_text(self, image_path: Path) -> OCRResult:
        """
        Extract text from an image using the best available backend.

        Args:
            image_path: Path to the image file

        Returns:
            OCRResult with extracted text
        """
        with log_operation(logger, "ocr", "extract_text"):
            if not image_path.exists():
                return OCRResult(error=f"Image file not found: {image_path}")

            result = self.active_backend.extract_text(image_path)

            logger.debug(
                f"OCR completed: {result.word_count} words, confidence={result.confidence:.2f}",
                context=LogContext(
                    "ocr",
                    "extract_text",
                    extra={
                        "backend": self.active_backend.name,
                        "has_text": result.has_text,
                    },
                ),
            )

            return result


def _clean_text(text: str) -> str:
    """Clean and normalize OCR text."""
    if not text:
        return ""

    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove control characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)

    # Strip leading/trailing whitespace
    text = text.strip()

    return text


def _detect_language(text: str) -> DetectedLanguage:
    """Simple language detection based on character patterns."""
    if not text:
        return DetectedLanguage.UNKNOWN

    # Count Devanagari characters (Hindi)
    devanagari_pattern = re.compile(r"[\u0900-\u097F]")
    devanagari_count = len(devanagari_pattern.findall(text))

    # Count ASCII letters (English)
    ascii_pattern = re.compile(r"[a-zA-Z]")
    ascii_count = len(ascii_pattern.findall(text))

    total_letters = devanagari_count + ascii_count
    if total_letters == 0:
        return DetectedLanguage.UNKNOWN

    devanagari_ratio = devanagari_count / total_letters
    ascii_ratio = ascii_count / total_letters

    # Thresholds for language detection
    if devanagari_ratio > 0.7:
        return DetectedLanguage.HINDI
    elif ascii_ratio > 0.7:
        return DetectedLanguage.ENGLISH
    elif devanagari_ratio > 0.2 and ascii_ratio > 0.2:
        return DetectedLanguage.HINGLISH
    elif ascii_ratio > 0.3:
        return DetectedLanguage.ENGLISH

    return DetectedLanguage.UNKNOWN


# Module-level singleton for convenience
_default_engine: Optional[OCREngine] = None


def get_ocr_engine() -> OCREngine:
    """Get the default OCR engine singleton."""
    global _default_engine
    if _default_engine is None:
        _default_engine = OCREngine()
    return _default_engine


def extract_text_from_image(image_path: Path) -> OCRResult:
    """
    Convenience function to extract text from an image.

    Args:
        image_path: Path to the image file

    Returns:
        OCRResult with extracted text
    """
    return get_ocr_engine().extract_text(image_path)
