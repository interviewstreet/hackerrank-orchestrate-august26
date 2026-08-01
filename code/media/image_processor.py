"""
Image Processor Module

Processes images for content extraction and analysis.
Combines OCR with content classification and scam detection.
"""

from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from code.config import get_config
from code.media.models import (
    ContentClassification,
    DetectedEntity,
    ImageAnalysisResult,
    MediaContentType,
    OCRResult,
    ScamIndicator,
    UrgencyLevel,
)
from code.media.ocr import OCREngine, get_ocr_engine
from code.utils.logging import LogContext, get_logger, log_operation

logger = get_logger("image_processor")


# Scam detection patterns
SCAM_PATTERNS = {
    "otp_request": {
        "patterns": [
            r"\botp\b",
            r"\bpin\b",
            r"\bpassword\b",
            r"\bverif(?:y|ication)\b",
            r"\bconfirm\s+(?:your|the)\b",
            r"\bshare\s+(?:your|the)?\s*(?:otp|pin|code)\b",
        ],
        "severity": 0.8,
        "description": "Requests for OTP, PIN, or password",
    },
    "account_threat": {
        "patterns": [
            r"\baccount\s+(?:blocked|suspended|locked|closed)\b",
            r"\b(?:will|shall)\s+be\s+(?:blocked|suspended|terminated)\b",
            r"\bunauthorized\s+(?:access|activity|transaction)\b",
            r"\bsecurity\s+alert\b",
            r"\bimmediate\s+action\s+required\b",
        ],
        "severity": 0.7,
        "description": "Account blocking or security threats",
    },
    "urgency_pressure": {
        "patterns": [
            r"\bact\s+now\b",
            r"\bwithin\s+\d+\s+(?:hours?|minutes?)\b",
            r"\blast\s+chance\b",
            r"\bexpir(?:e|es|ing|ed)\s+(?:soon|today|now)\b",
            r"\blimited\s+time\b",
            r"\bhurry\b",
            r"\burgent(?:ly)?\b",
        ],
        "severity": 0.5,
        "description": "Urgency and pressure tactics",
    },
    "suspicious_link": {
        "patterns": [
            r"https?://(?:bit\.ly|tinyurl|t\.co|goo\.gl|rb\.gy|ow\.ly)/",
            r"https?://[a-z0-9-]+\.(xyz|tk|ml|ga|cf|gq)/",
            r"click\s+(?:here|below|now|this)\s+(?:link|button)",
        ],
        "severity": 0.6,
        "description": "Suspicious or shortened links",
    },
    "payment_fraud": {
        "patterns": [
            r"\btransfer\s+(?:money|amount|funds)\b",
            r"\bpayment\s+(?:failed|pending|required)\b",
            r"\bpay\s+(?:now|immediately|within)\b",
            r"\brefund\s+(?:pending|processing)\b",
            r"\bcashback\s+(?:offer|bonus|reward)\b",
        ],
        "severity": 0.7,
        "description": "Payment fraud indicators",
    },
    "lottery_scam": {
        "patterns": [
            r"\byou(?:'ve)?\s+won\b",
            r"\blottery\b",
            r"\bjackpot\b",
            r"\bprize\s+(?:money|winner)\b",
            r"\bcongratulations?\b.*\bwon\b",
            r"\bclaim\s+(?:your|the)\s+(?:prize|reward|money)\b",
        ],
        "severity": 0.9,
        "description": "Lottery or prize scam",
    },
    "impersonation": {
        "patterns": [
            r"\bfrom\s+(?:your\s+)?bank\b",
            r"\bofficial\s+(?:notice|notification|message)\b",
            r"\bgovernment\s+(?:notice|notification)\b",
            r"\btax\s+(?:refund|notice|alert)\b",
            r"\bkyc\s+(?:update|verification|pending)\b",
        ],
        "severity": 0.7,
        "description": "Impersonation of official entities",
    },
}

# Content type detection patterns
CONTENT_PATTERNS = {
    MediaContentType.PROMOTION: [
        r"\bsale\b",
        r"\bdiscount\b",
        r"\boff(?:er)?\b",
        r"\%\s*off\b",
        r"\bfree\b",
        r"\bdeal\b",
        r"\bpromo(?:tion)?\b",
        r"\bspecial\s+offer\b",
        r"\bbuy\s+\d+\s+get\b",
        r"\bcoupon\b",
        r"\bcode\s*:\s*[A-Z0-9]+\b",
    ],
    MediaContentType.PAYMENT: [
        r"\bpayment\b",
        r"\binvoice\b",
        r"\bbill\b",
        r"\bamount\b",
        r"₹\s*\d+",
        r"\brs\.?\s*\d+",
        r"\brupees?\b",
        r"\btransaction\b",
        r"\bbalance\b",
        r"\baccount\s+(?:no|number)\b",
    ],
    MediaContentType.EVENT: [
        r"\bevent\b",
        r"\binvit(?:e|ation)\b",
        r"\bceremony\b",
        r"\bwedding\b",
        r"\bparty\b",
        r"\bcelebrat(?:e|ion)\b",
        r"\bdate\s*:\s*\d+",
        r"\bvenue\s*:",
        r"\btime\s*:\s*\d+",
        r"\brsvp\b",
    ],
    MediaContentType.DOCUMENT: [
        r"\bform\b",
        r"\bapplication\b",
        r"\bcertificate\b",
        r"\bpermission\b",
        r"\bconsent\b",
        r"\bsignature\b",
        r"\bofficial\s+use\b",
        r"\bdate\s+of\s+(?:birth|issue)\b",
        r"\bregistration\b",
    ],
    MediaContentType.GREETING: [
        r"\bgood\s+morning\b",
        r"\bgood\s+evening\b",
        r"\bgood\s+night\b",
        r"\bhappy\s+(?:birthday|anniversary|diwali|holi|eid|christmas)\b",
        r"\bwish(?:ing|es)?\b",
        r"\bblessing\b",
        r"\bprayer\b",
    ],
    MediaContentType.QR_CODE: [
        r"\bscan\s+(?:to|for|this)\b",
        r"\bqr\s+code\b",
        r"\bpay\s+using\b",
        r"\bupi\b",
        r"\bpaytm\b",
        r"\bgpay\b",
        r"\bphonepe\b",
    ],
}

# Entity extraction patterns
ENTITY_PATTERNS = {
    "phone": r"(?:\+91[-\s]?)?[6-9]\d{9}",
    "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    "url": r"https?://[^\s<>\"{}|\\^`\[\]]+",
    "upi_id": r"[a-zA-Z0-9._-]+@[a-z]+",
    "pan": r"[A-Z]{5}\d{4}[A-Z]",
    "aadhaar": r"\d{4}\s?\d{4}\s?\d{4}",
    "amount": r"(?:₹|rs\.?|inr)\s*[\d,]+(?:\.\d{2})?",
    "date": r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}",
    "time": r"\d{1,2}:\d{2}\s*(?:am|pm|AM|PM)?",
    "otp": r"\b\d{4,6}\b",
    "account_number": r"\b\d{9,18}\b",
    "ifsc": r"[A-Z]{4}0[A-Z0-9]{6}",
}

# Urgency keywords
URGENCY_KEYWORDS = {
    UrgencyLevel.HIGH: [
        "urgent", "immediate", "now", "emergency", "critical",
        "asap", "today", "within hours", "expires soon",
    ],
    UrgencyLevel.MEDIUM: [
        "important", "reminder", "deadline", "soon", "pending",
        "action required", "please respond",
    ],
    UrgencyLevel.LOW: [
        "fyi", "update", "information", "notice", "heads up",
    ],
}


class MediaCache:
    """Simple in-memory cache for processed media results."""

    def __init__(self, max_size: int = 100):
        self._cache: dict[str, ImageAnalysisResult] = {}
        self._max_size = max_size

    def _compute_key(self, file_path: Path) -> str:
        """Compute cache key based on file path and modification time."""
        stat = file_path.stat()
        key_data = f"{file_path.absolute()}:{stat.st_mtime}:{stat.st_size}"
        return hashlib.md5(key_data.encode()).hexdigest()

    def get(self, file_path: Path) -> Optional[ImageAnalysisResult]:
        """Get cached result if available."""
        key = self._compute_key(file_path)
        result = self._cache.get(key)
        if result:
            # Update from_cache flag
            result.from_cache = True
        return result

    def set(self, file_path: Path, result: ImageAnalysisResult) -> None:
        """Cache a result."""
        if len(self._cache) >= self._max_size:
            # Simple eviction: remove oldest entries
            oldest_keys = list(self._cache.keys())[: self._max_size // 4]
            for key in oldest_keys:
                del self._cache[key]

        key = self._compute_key(file_path)
        self._cache[key] = result

    def clear(self) -> None:
        """Clear the cache."""
        self._cache.clear()


class ImageProcessor:
    """
    Processes images for text extraction and content analysis.

    Combines OCR with pattern-based content classification
    and scam detection.
    """

    def __init__(
        self,
        ocr_engine: Optional[OCREngine] = None,
        enable_cache: bool = True,
    ):
        """
        Initialize the image processor.

        Args:
            ocr_engine: OCR engine to use (default: global singleton)
            enable_cache: Whether to cache processed results
        """
        self._ocr = ocr_engine or get_ocr_engine()
        self._cache = MediaCache() if enable_cache else None
        self._config = get_config()

    def process(self, image_path: Path, image_id: str = "") -> ImageAnalysisResult:
        """
        Process an image and extract all relevant information.

        Args:
            image_path: Path to the image file
            image_id: Image identifier (optional)

        Returns:
            ImageAnalysisResult with all extracted information
        """
        with log_operation(logger, "image_processor", "process"):
            start_time = time.perf_counter()

            # Check cache first
            if self._cache:
                cached = self._cache.get(image_path)
                if cached:
                    logger.debug(f"Cache hit for image {image_id}")
                    return cached

            # Run OCR
            ocr_result = self._ocr.extract_text(image_path)

            # Build result
            result = self._analyze_image(
                image_path=image_path,
                image_id=image_id or image_path.stem,
                ocr_result=ocr_result,
            )

            result.processing_time_ms = (time.perf_counter() - start_time) * 1000

            # Cache result
            if self._cache:
                self._cache.set(image_path, result)

            logger.info(
                f"Processed image {image_id}: "
                f"type={result.content_classification.primary_type.value}, "
                f"scam_score={result.scam_score:.2f}",
                context=LogContext(
                    "image_processor",
                    "process",
                    extra={
                        "word_count": ocr_result.word_count,
                        "has_text": ocr_result.has_text,
                    },
                ),
            )

            return result

    def _analyze_image(
        self,
        image_path: Path,
        image_id: str,
        ocr_result: OCRResult,
    ) -> ImageAnalysisResult:
        """Analyze image content based on OCR result."""
        text = ocr_result.cleaned_text.lower()

        # Detect content type
        content_classification = self._classify_content(text)

        # Extract entities
        entities = self._extract_entities(ocr_result.cleaned_text)

        # Detect scam indicators
        scam_indicators = self._detect_scam_indicators(text)

        # Calculate scam score
        scam_score = self._calculate_scam_score(scam_indicators)

        # Check for QR code mentions (actual QR detection would require CV)
        has_qr = self._check_qr_code_indicators(text, image_path)

        # Determine urgency
        urgency = self._detect_urgency(text)

        # Generate summary
        summary = self._generate_summary(
            ocr_result, content_classification, scam_indicators, urgency
        )

        return ImageAnalysisResult(
            image_id=image_id,
            file_path=str(image_path),
            ocr_result=ocr_result,
            content_classification=content_classification,
            detected_entities=entities,
            scam_indicators=scam_indicators,
            has_qr_code=has_qr,
            qr_code_content=None,  # Would need actual QR decoder
            urgency_level=urgency,
            scam_score=scam_score,
            summary=summary,
            processed_at=datetime.now(),
        )

    def _classify_content(self, text: str) -> ContentClassification:
        """Classify content based on text patterns."""
        scores: dict[MediaContentType, float] = {}

        for content_type, patterns in CONTENT_PATTERNS.items():
            matches = 0
            for pattern in patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    matches += 1
            if matches > 0:
                scores[content_type] = min(1.0, matches * 0.3)

        if not scores:
            return ContentClassification(
                primary_type=MediaContentType.UNKNOWN,
                confidence=0.5,
            )

        # Sort by score
        sorted_types = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        primary = sorted_types[0]
        secondary = [t for t, s in sorted_types[1:3] if s > 0.3]

        # Extract keywords that matched
        keywords = []
        for pattern in CONTENT_PATTERNS.get(primary[0], []):
            matches = re.findall(pattern, text, re.IGNORECASE)
            keywords.extend(matches[:3])

        return ContentClassification(
            primary_type=primary[0],
            secondary_types=secondary,
            confidence=min(0.95, primary[1]),
            keywords=list(set(keywords))[:10],
        )

    def _extract_entities(self, text: str) -> list[DetectedEntity]:
        """Extract entities from text."""
        entities = []

        for entity_type, pattern in ENTITY_PATTERNS.items():
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append(
                    DetectedEntity(
                        entity_type=entity_type,
                        value=match.group(),
                        confidence=0.8,
                        start_pos=match.start(),
                        end_pos=match.end(),
                    )
                )

        return entities

    def _detect_scam_indicators(self, text: str) -> list[ScamIndicator]:
        """Detect scam indicators in text."""
        indicators = []

        for indicator_type, config in SCAM_PATTERNS.items():
            for pattern in config["patterns"]:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    indicators.append(
                        ScamIndicator(
                            indicator_type=indicator_type,
                            description=config["description"],
                            severity=config["severity"],
                            matched_pattern=pattern,
                            evidence=match.group(),
                        )
                    )
                    break  # One match per indicator type

        return indicators

    def _calculate_scam_score(self, indicators: list[ScamIndicator]) -> float:
        """Calculate overall scam score from indicators."""
        if not indicators:
            return 0.0

        # Combine severities with diminishing returns
        total_severity = 0.0
        for i, indicator in enumerate(sorted(indicators, key=lambda x: x.severity, reverse=True)):
            # Each subsequent indicator contributes less
            weight = 1.0 / (i + 1)
            total_severity += indicator.severity * weight

        # Normalize to 0-1 range
        return min(1.0, total_severity / 2.0)

    def _check_qr_code_indicators(self, text: str, image_path: Path) -> bool:
        """Check for QR code indicators (text-based heuristic)."""
        qr_keywords = ["scan", "qr", "upi", "pay using", "paytm", "gpay", "phonepe"]
        for keyword in qr_keywords:
            if keyword in text:
                return True

        # Could add actual QR detection with pyzbar here
        try:
            from pyzbar.pyzbar import decode
            from PIL import Image

            image = Image.open(image_path)
            qr_codes = decode(image)
            return len(qr_codes) > 0
        except ImportError:
            pass
        except Exception:
            pass

        return False

    def _detect_urgency(self, text: str) -> UrgencyLevel:
        """Detect urgency level from text."""
        text_lower = text.lower()

        for level in [UrgencyLevel.HIGH, UrgencyLevel.MEDIUM, UrgencyLevel.LOW]:
            for keyword in URGENCY_KEYWORDS[level]:
                if keyword in text_lower:
                    return level

        return UrgencyLevel.NONE

    def _generate_summary(
        self,
        ocr_result: OCRResult,
        classification: ContentClassification,
        scam_indicators: list[ScamIndicator],
        urgency: UrgencyLevel,
    ) -> str:
        """Generate a brief summary of the image content."""
        parts = []

        if not ocr_result.has_text:
            return "Image with no extractable text"

        # Content type
        type_desc = classification.primary_type.value.replace("_", " ").title()
        parts.append(f"{type_desc} content")

        # Word count
        if ocr_result.word_count > 0:
            parts.append(f"with {ocr_result.word_count} words")

        # Scam warning
        if scam_indicators:
            parts.append(f"({len(scam_indicators)} scam indicator(s) detected)")

        # Urgency
        if urgency != UrgencyLevel.NONE:
            parts.append(f"[{urgency.value} urgency]")

        return " ".join(parts)

    def clear_cache(self) -> None:
        """Clear the result cache."""
        if self._cache:
            self._cache._cache.clear()
            logger.info("Image processor cache cleared")


# Module-level singleton
_default_processor: Optional[ImageProcessor] = None


def get_image_processor() -> ImageProcessor:
    """Get the default image processor singleton."""
    global _default_processor
    if _default_processor is None:
        _default_processor = ImageProcessor()
    return _default_processor


def process_image(image_path: Path, image_id: str = "") -> ImageAnalysisResult:
    """
    Convenience function to process an image.

    Args:
        image_path: Path to the image file
        image_id: Optional image identifier

    Returns:
        ImageAnalysisResult with analysis
    """
    return get_image_processor().process(image_path, image_id)
