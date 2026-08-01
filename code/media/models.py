"""
Media Processing Models

Pydantic models for media processing outputs including
OCR results, transcriptions, and unified media analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class MediaContentType(str, Enum):
    """Detected content type in media."""

    PROMOTION = "promotion"
    PAYMENT = "payment"
    EVENT = "event"
    DOCUMENT = "document"
    GREETING = "greeting"
    PERSONAL = "personal"
    PRODUCT = "product"
    QR_CODE = "qr_code"
    SCREENSHOT = "screenshot"
    SCAM = "scam"
    UNKNOWN = "unknown"


class DetectedLanguage(str, Enum):
    """Detected language in media."""

    ENGLISH = "en"
    HINDI = "hi"
    HINGLISH = "hi-en"  # Mixed Hindi-English
    UNKNOWN = "unknown"


class UrgencyLevel(str, Enum):
    """Urgency level of media content."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NONE = "none"


class OCRResult(BaseModel):
    """Result from OCR processing."""

    raw_text: str = Field("", description="Raw extracted text")
    cleaned_text: str = Field("", description="Cleaned and normalized text")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="OCR confidence score")
    language: DetectedLanguage = Field(
        DetectedLanguage.UNKNOWN, description="Detected language"
    )
    word_count: int = Field(0, ge=0, description="Number of words extracted")
    has_text: bool = Field(False, description="Whether any text was found")
    processing_time_ms: float = Field(0.0, description="Processing time in milliseconds")
    error: Optional[str] = Field(None, description="Error message if OCR failed")

    @property
    def is_successful(self) -> bool:
        """Check if OCR was successful."""
        return self.error is None and self.has_text


class TranscriptionResult(BaseModel):
    """Result from audio transcription."""

    raw_transcript: str = Field("", description="Raw transcript text")
    cleaned_transcript: str = Field("", description="Cleaned transcript")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Transcription confidence")
    language: DetectedLanguage = Field(
        DetectedLanguage.UNKNOWN, description="Detected language"
    )
    duration_seconds: float = Field(0.0, ge=0.0, description="Audio duration")
    word_count: int = Field(0, ge=0, description="Number of words")
    has_speech: bool = Field(False, description="Whether speech was detected")
    processing_time_ms: float = Field(0.0, description="Processing time in milliseconds")
    error: Optional[str] = Field(None, description="Error message if transcription failed")

    @property
    def is_successful(self) -> bool:
        """Check if transcription was successful."""
        return self.error is None


class DetectedEntity(BaseModel):
    """An entity detected in media content."""

    entity_type: str = Field(..., description="Type of entity (phone, url, otp, etc.)")
    value: str = Field(..., description="The detected value")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Detection confidence")
    start_pos: Optional[int] = Field(None, description="Start position in text")
    end_pos: Optional[int] = Field(None, description="End position in text")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class ScamIndicator(BaseModel):
    """A scam indicator found in media."""

    indicator_type: str = Field(..., description="Type of scam indicator")
    description: str = Field(..., description="Description of the indicator")
    severity: float = Field(0.0, ge=0.0, le=1.0, description="Severity score")
    matched_pattern: Optional[str] = Field(None, description="Pattern that matched")
    evidence: str = Field("", description="Text evidence")


class ContentClassification(BaseModel):
    """Classification of media content."""

    primary_type: MediaContentType = Field(
        MediaContentType.UNKNOWN, description="Primary content type"
    )
    secondary_types: list[MediaContentType] = Field(
        default_factory=list, description="Secondary content types"
    )
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Classification confidence")
    keywords: list[str] = Field(default_factory=list, description="Detected keywords")
    topics: list[str] = Field(default_factory=list, description="Detected topics")


class ImageAnalysisResult(BaseModel):
    """Complete result from image analysis."""

    image_id: str = Field(..., description="Image identifier")
    file_path: str = Field(..., description="Path to image file")
    ocr_result: OCRResult = Field(default_factory=OCRResult, description="OCR result")
    content_classification: ContentClassification = Field(
        default_factory=ContentClassification, description="Content classification"
    )
    detected_entities: list[DetectedEntity] = Field(
        default_factory=list, description="Detected entities"
    )
    scam_indicators: list[ScamIndicator] = Field(
        default_factory=list, description="Scam indicators"
    )
    has_qr_code: bool = Field(False, description="Whether QR code was detected")
    qr_code_content: Optional[str] = Field(None, description="QR code content if detected")
    urgency_level: UrgencyLevel = Field(
        UrgencyLevel.NONE, description="Detected urgency level"
    )
    scam_score: float = Field(0.0, ge=0.0, le=1.0, description="Scam probability score")
    summary: str = Field("", description="Brief summary of image content")
    processing_time_ms: float = Field(0.0, description="Total processing time")
    processed_at: datetime = Field(
        default_factory=datetime.now, description="Processing timestamp"
    )
    from_cache: bool = Field(False, description="Whether result came from cache")

    @property
    def extracted_text(self) -> str:
        """Get the cleaned extracted text."""
        return self.ocr_result.cleaned_text

    @property
    def is_suspicious(self) -> bool:
        """Check if image has suspicious content."""
        return self.scam_score > 0.5 or len(self.scam_indicators) > 0


class VoiceAnalysisResult(BaseModel):
    """Complete result from voice note analysis."""

    voice_note_id: str = Field(..., description="Voice note identifier")
    file_path: str = Field(..., description="Path to audio file")
    transcription: TranscriptionResult = Field(
        default_factory=TranscriptionResult, description="Transcription result"
    )
    content_classification: ContentClassification = Field(
        default_factory=ContentClassification, description="Content classification"
    )
    detected_entities: list[DetectedEntity] = Field(
        default_factory=list, description="Detected entities"
    )
    scam_indicators: list[ScamIndicator] = Field(
        default_factory=list, description="Scam indicators"
    )
    urgency_level: UrgencyLevel = Field(
        UrgencyLevel.NONE, description="Detected urgency level"
    )
    scam_score: float = Field(0.0, ge=0.0, le=1.0, description="Scam probability score")
    summary: str = Field("", description="Brief summary of voice content")
    processing_time_ms: float = Field(0.0, description="Total processing time")
    processed_at: datetime = Field(
        default_factory=datetime.now, description="Processing timestamp"
    )
    from_cache: bool = Field(False, description="Whether result came from cache")

    @property
    def extracted_text(self) -> str:
        """Get the cleaned transcript."""
        return self.transcription.cleaned_transcript

    @property
    def is_suspicious(self) -> bool:
        """Check if voice note has suspicious content."""
        return self.scam_score > 0.5 or len(self.scam_indicators) > 0


class MediaAnalysisResult(BaseModel):
    """Unified result from any media analysis."""

    media_id: str = Field(..., description="Media identifier")
    media_type: str = Field(..., description="Type: 'image' or 'voice'")
    extracted_text: str = Field("", description="Extracted/transcribed text")
    summary: str = Field("", description="Brief summary of content")
    detected_entities: list[DetectedEntity] = Field(
        default_factory=list, description="All detected entities"
    )
    content_classification: ContentClassification = Field(
        default_factory=ContentClassification, description="Content classification"
    )
    language: DetectedLanguage = Field(
        DetectedLanguage.UNKNOWN, description="Detected language"
    )
    urgency_score: float = Field(0.0, ge=0.0, le=1.0, description="Urgency score")
    scam_score: float = Field(0.0, ge=0.0, le=1.0, description="Scam probability")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Overall confidence")
    scam_indicators: list[ScamIndicator] = Field(
        default_factory=list, description="Scam indicators found"
    )
    processing_time_ms: float = Field(0.0, description="Processing time")
    processed_at: datetime = Field(
        default_factory=datetime.now, description="Processing timestamp"
    )
    from_cache: bool = Field(False, description="Whether from cache")
    error: Optional[str] = Field(None, description="Error if processing failed")

    @classmethod
    def from_image_result(cls, result: ImageAnalysisResult) -> "MediaAnalysisResult":
        """Create from ImageAnalysisResult."""
        return cls(
            media_id=result.image_id,
            media_type="image",
            extracted_text=result.extracted_text,
            summary=result.summary,
            detected_entities=result.detected_entities,
            content_classification=result.content_classification,
            language=result.ocr_result.language,
            urgency_score=_urgency_to_score(result.urgency_level),
            scam_score=result.scam_score,
            confidence=result.ocr_result.confidence,
            scam_indicators=result.scam_indicators,
            processing_time_ms=result.processing_time_ms,
            processed_at=result.processed_at,
            from_cache=result.from_cache,
        )

    @classmethod
    def from_voice_result(cls, result: VoiceAnalysisResult) -> "MediaAnalysisResult":
        """Create from VoiceAnalysisResult."""
        return cls(
            media_id=result.voice_note_id,
            media_type="voice",
            extracted_text=result.extracted_text,
            summary=result.summary,
            detected_entities=result.detected_entities,
            content_classification=result.content_classification,
            language=result.transcription.language,
            urgency_score=_urgency_to_score(result.urgency_level),
            scam_score=result.scam_score,
            confidence=result.transcription.confidence,
            scam_indicators=result.scam_indicators,
            processing_time_ms=result.processing_time_ms,
            processed_at=result.processed_at,
            from_cache=result.from_cache,
        )

    @classmethod
    def create_error(
        cls, media_id: str, media_type: str, error: str
    ) -> "MediaAnalysisResult":
        """Create an error result."""
        return cls(
            media_id=media_id,
            media_type=media_type,
            error=error,
        )

    @property
    def is_successful(self) -> bool:
        """Check if processing was successful."""
        return self.error is None

    @property
    def is_suspicious(self) -> bool:
        """Check if media has suspicious content."""
        return self.scam_score > 0.5 or len(self.scam_indicators) > 0


def _urgency_to_score(level: UrgencyLevel) -> float:
    """Convert urgency level to numeric score."""
    mapping = {
        UrgencyLevel.HIGH: 0.9,
        UrgencyLevel.MEDIUM: 0.6,
        UrgencyLevel.LOW: 0.3,
        UrgencyLevel.NONE: 0.0,
    }
    return mapping.get(level, 0.0)
