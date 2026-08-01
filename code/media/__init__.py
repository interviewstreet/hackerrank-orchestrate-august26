"""
Media Processing Package

Provides image and voice note processing capabilities including:
- OCR text extraction (EasyOCR, Tesseract)
- Speech-to-text transcription (Whisper)
- Content classification
- Scam detection
- Entity extraction
"""

from code.media.image_processor import ImageProcessor
from code.media.models import (
    ContentClassification,
    DetectedEntity,
    DetectedLanguage,
    ImageAnalysisResult,
    MediaAnalysisResult,
    MediaContentType,
    OCRResult,
    ScamIndicator,
    TranscriptionResult,
    UrgencyLevel,
    VoiceAnalysisResult,
)
from code.media.ocr import (
    EasyOCRBackend,
    FallbackOCRBackend,
    OCRBackend,
    OCREngine,
    TesseractBackend,
    extract_text_from_image,
    get_ocr_engine,
)
from code.media.transcription import (
    FallbackTranscriptionBackend,
    TranscriptionBackend,
    TranscriptionEngine,
    WhisperBackend,
    get_transcription_engine,
    transcribe_audio,
)
from code.media.voice_processor import VoiceProcessor

__all__ = [
    # Models
    "MediaContentType",
    "DetectedLanguage",
    "UrgencyLevel",
    "OCRResult",
    "TranscriptionResult",
    "DetectedEntity",
    "ScamIndicator",
    "ContentClassification",
    "ImageAnalysisResult",
    "VoiceAnalysisResult",
    "MediaAnalysisResult",
    # OCR
    "OCRBackend",
    "EasyOCRBackend",
    "TesseractBackend",
    "FallbackOCRBackend",
    "OCREngine",
    "get_ocr_engine",
    "extract_text_from_image",
    # Transcription
    "TranscriptionBackend",
    "WhisperBackend",
    "FallbackTranscriptionBackend",
    "TranscriptionEngine",
    "get_transcription_engine",
    "transcribe_audio",
    # Processors
    "ImageProcessor",
    "VoiceProcessor",
]
