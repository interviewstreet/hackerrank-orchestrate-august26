"""
Voice Processor Module

Processes voice notes for transcription and content analysis.
Combines ASR with content classification and scam detection.
"""

from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from code.config import get_config
from code.media.models import (
    ContentClassification,
    DetectedEntity,
    MediaContentType,
    ScamIndicator,
    TranscriptionResult,
    UrgencyLevel,
    VoiceAnalysisResult,
)
from code.media.transcription import TranscriptionEngine, get_transcription_engine
from code.utils.logging import LogContext, get_logger, log_operation

logger = get_logger("voice_processor")


# Scam detection patterns for voice (similar to image but voice-specific additions)
VOICE_SCAM_PATTERNS = {
    "otp_request": {
        "patterns": [
            r"\botp\b",
            r"\bpin\b",
            r"\bpassword\b",
            r"\bverif(?:y|ication)\b",
            r"\bconfirm\s+(?:your|the)\b",
            r"\bshare\s+(?:your|the)?\s*(?:otp|pin|code)\b",
            r"\btell\s+me\s+(?:your|the)\s+(?:otp|pin|code)\b",
            r"\bbatao\b.*(?:otp|pin)\b",  # Hindi
            r"\bbata\s+do\b",  # Hindi: "tell me"
        ],
        "severity": 0.85,
        "description": "Requests for OTP, PIN, or password in speech",
    },
    "account_threat": {
        "patterns": [
            r"\baccount\s+(?:blocked|suspended|locked|closed)\b",
            r"\b(?:will|shall)\s+be\s+(?:blocked|suspended|terminated)\b",
            r"\bunauthorized\s+(?:access|activity|transaction)\b",
            r"\bsecurity\s+(?:alert|breach|issue)\b",
            r"\bfraud(?:ulent)?\s+(?:activity|transaction)\b",
            r"\bblock\s+ho\s+(?:jayega|gaya)\b",  # Hindi
        ],
        "severity": 0.75,
        "description": "Account blocking or security threats",
    },
    "urgency_pressure": {
        "patterns": [
            r"\bact\s+now\b",
            r"\bwithin\s+\d+\s+(?:hours?|minutes?)\b",
            r"\blast\s+chance\b",
            r"\bimmediately\b",
            r"\burgent(?:ly)?\b",
            r"\bjaldi\s+(?:karo|kijiye)\b",  # Hindi: "do it fast"
            r"\babhi\s+(?:abhi|turant)\b",  # Hindi: "right now"
        ],
        "severity": 0.55,
        "description": "Urgency and pressure tactics in speech",
    },
    "money_request": {
        "patterns": [
            r"\btransfer\s+(?:money|amount|funds)\b",
            r"\bsend\s+(?:money|amount|payment)\b",
            r"\bpay\s+(?:now|immediately|within)\b",
            r"\bpayment\s+(?:required|pending|due)\b",
            r"\bpaise\s+(?:bhejo|do|transfer)\b",  # Hindi
            r"\brupees?\s+(?:send|transfer)\b",
        ],
        "severity": 0.7,
        "description": "Direct money requests",
    },
    "impersonation": {
        "patterns": [
            r"\bbank\s+(?:se|from)\b",
            r"\bbank\s+(?:manager|officer|executive)\b",
            r"\bpolice\s+(?:station|officer)\b",
            r"\bgovernment\s+(?:officer|official)\b",
            r"\bcustomer\s+(?:care|support|service)\b",
            r"\brbi\b",
            r"\bincome\s+tax\b",
        ],
        "severity": 0.7,
        "description": "Impersonation of official entities",
    },
    "lottery_scam": {
        "patterns": [
            r"\byou(?:'ve)?\s+won\b",
            r"\blottery\b",
            r"\bprize\s+(?:money|winner)\b",
            r"\bcongratulations?\b",
            r"\bclaim\s+(?:your|the)\s+(?:prize|reward|money)\b",
            r"\blucky\s+(?:winner|draw)\b",
        ],
        "severity": 0.9,
        "description": "Lottery or prize scam",
    },
    "threat_coercion": {
        "patterns": [
            r"\barrest\b",
            r"\bjail\b",
            r"\bpolice\s+(?:case|complaint)\b",
            r"\blegal\s+(?:action|notice)\b",
            r"\bcourt\b",
            r"\bwarrant\b",
            r"\bgirftar\b",  # Hindi: arrest
        ],
        "severity": 0.8,
        "description": "Threats of arrest or legal action",
    },
}

# Voice-specific content patterns
VOICE_CONTENT_PATTERNS = {
    MediaContentType.PERSONAL: [
        r"\bhow\s+are\s+you\b",
        r"\bmiss\s+you\b",
        r"\blove\s+you\b",
        r"\bhope\s+you(?:'re)?\b",
        r"\btake\s+care\b",
        r"\bhappy\s+birthday\b",
    ],
    MediaContentType.PAYMENT: [
        r"\bpayment\b",
        r"\btransfer\b",
        r"\bmoney\b",
        r"\brupees?\b",
        r"\bpaise\b",
        r"\baccount\b",
        r"\bupi\b",
    ],
    MediaContentType.EVENT: [
        r"\bmeeting\b",
        r"\bparty\b",
        r"\bwedding\b",
        r"\bfunction\b",
        r"\bevent\b",
        r"\binvit(?:e|ation)\b",
    ],
    MediaContentType.GREETING: [
        r"\bgood\s+morning\b",
        r"\bgood\s+evening\b",
        r"\bgood\s+night\b",
        r"\bhello\b",
        r"\bnamaste\b",
        r"\bsalam\b",
    ],
    MediaContentType.SCAM: [
        r"\botp\b",
        r"\bverif(?:y|ication)\b",
        r"\bblocked\b",
        r"\bsuspended\b",
        r"\blottery\b",
        r"\bprize\b",
        r"\bwon\b",
    ],
}

# Entity extraction patterns for voice
VOICE_ENTITY_PATTERNS = {
    "phone": r"(?:\+91[-\s]?)?[6-9]\d{9}",
    "amount": r"(?:₹|rs\.?|rupees?|paise)\s*[\d,]+(?:\.\d{2})?",
    "otp_digits": r"\b(?:otp|pin|code)?\s*(?:is\s*)?\d{4,6}\b",
    "time_reference": r"\b(?:at\s+)?\d{1,2}(?::\d{2})?\s*(?:am|pm|o'clock|baje)?\b",
    "date_reference": r"\b(?:on\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|today|tomorrow|kal|parson)\b",
    "name": r"\b(?:mr\.?|mrs\.?|ms\.?|shri|smt\.?)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b",
}

# Urgency keywords for voice
VOICE_URGENCY_KEYWORDS = {
    UrgencyLevel.HIGH: [
        "urgent", "emergency", "immediately", "right now", "asap",
        "jaldi", "abhi abhi", "turant", "emergency",
    ],
    UrgencyLevel.MEDIUM: [
        "important", "please call back", "need to talk", "waiting",
        "zaruri", "call karo",
    ],
    UrgencyLevel.LOW: [
        "when you can", "no hurry", "just wanted to say",
        "jab time mile",
    ],
}


class VoiceCache:
    """Simple in-memory cache for processed voice results."""

    def __init__(self, max_size: int = 50):
        self._cache: dict[str, VoiceAnalysisResult] = {}
        self._max_size = max_size

    def _compute_key(self, file_path: Path) -> str:
        """Compute cache key based on file path and modification time."""
        stat = file_path.stat()
        key_data = f"{file_path.absolute()}:{stat.st_mtime}:{stat.st_size}"
        return hashlib.md5(key_data.encode()).hexdigest()

    def get(self, file_path: Path) -> Optional[VoiceAnalysisResult]:
        """Get cached result if available."""
        key = self._compute_key(file_path)
        result = self._cache.get(key)
        if result:
            result.from_cache = True
        return result

    def set(self, file_path: Path, result: VoiceAnalysisResult) -> None:
        """Cache a result."""
        if len(self._cache) >= self._max_size:
            oldest_keys = list(self._cache.keys())[: self._max_size // 4]
            for key in oldest_keys:
                del self._cache[key]

        key = self._compute_key(file_path)
        self._cache[key] = result

    def clear(self) -> None:
        """Clear the cache."""
        self._cache.clear()


class VoiceProcessor:
    """
    Processes voice notes for transcription and content analysis.

    Combines ASR with pattern-based content classification
    and scam detection.
    """

    def __init__(
        self,
        transcription_engine: Optional[TranscriptionEngine] = None,
        enable_cache: bool = True,
    ):
        """
        Initialize the voice processor.

        Args:
            transcription_engine: ASR engine to use (default: global singleton)
            enable_cache: Whether to cache processed results
        """
        self._asr = transcription_engine or get_transcription_engine()
        self._cache = VoiceCache() if enable_cache else None
        self._config = get_config()

    def process(self, audio_path: Path, voice_note_id: str = "") -> VoiceAnalysisResult:
        """
        Process a voice note and extract all relevant information.

        Args:
            audio_path: Path to the audio file
            voice_note_id: Voice note identifier (optional)

        Returns:
            VoiceAnalysisResult with all extracted information
        """
        with log_operation(logger, "voice_processor", "process"):
            start_time = time.perf_counter()

            # Check cache first
            if self._cache:
                cached = self._cache.get(audio_path)
                if cached:
                    logger.debug(f"Cache hit for voice note {voice_note_id}")
                    return cached

            # Run transcription
            transcription = self._asr.transcribe(audio_path)

            # Build result
            result = self._analyze_voice(
                audio_path=audio_path,
                voice_note_id=voice_note_id or audio_path.stem,
                transcription=transcription,
            )

            result.processing_time_ms = (time.perf_counter() - start_time) * 1000

            # Cache result
            if self._cache:
                self._cache.set(audio_path, result)

            logger.info(
                f"Processed voice note {voice_note_id}: "
                f"type={result.content_classification.primary_type.value}, "
                f"scam_score={result.scam_score:.2f}, "
                f"duration={transcription.duration_seconds:.1f}s",
                context=LogContext(
                    "voice_processor",
                    "process",
                    extra={
                        "word_count": transcription.word_count,
                        "has_speech": transcription.has_speech,
                    },
                ),
            )

            return result

    def _analyze_voice(
        self,
        audio_path: Path,
        voice_note_id: str,
        transcription: TranscriptionResult,
    ) -> VoiceAnalysisResult:
        """Analyze voice content based on transcription."""
        text = transcription.cleaned_transcript.lower()

        # Detect content type
        content_classification = self._classify_content(text)

        # Extract entities
        entities = self._extract_entities(transcription.cleaned_transcript)

        # Detect scam indicators
        scam_indicators = self._detect_scam_indicators(text)

        # Calculate scam score
        scam_score = self._calculate_scam_score(scam_indicators)

        # Determine urgency
        urgency = self._detect_urgency(text)

        # Generate summary
        summary = self._generate_summary(
            transcription, content_classification, scam_indicators, urgency
        )

        return VoiceAnalysisResult(
            voice_note_id=voice_note_id,
            file_path=str(audio_path),
            transcription=transcription,
            content_classification=content_classification,
            detected_entities=entities,
            scam_indicators=scam_indicators,
            urgency_level=urgency,
            scam_score=scam_score,
            summary=summary,
            processed_at=datetime.now(),
        )

    def _classify_content(self, text: str) -> ContentClassification:
        """Classify content based on transcription patterns."""
        scores: dict[MediaContentType, float] = {}

        for content_type, patterns in VOICE_CONTENT_PATTERNS.items():
            matches = 0
            for pattern in patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    matches += 1
            if matches > 0:
                scores[content_type] = min(1.0, matches * 0.35)

        if not scores:
            return ContentClassification(
                primary_type=MediaContentType.PERSONAL,  # Default for voice
                confidence=0.5,
            )

        # Sort by score
        sorted_types = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        primary = sorted_types[0]
        secondary = [t for t, s in sorted_types[1:3] if s > 0.3]

        # Extract keywords that matched
        keywords = []
        for pattern in VOICE_CONTENT_PATTERNS.get(primary[0], []):
            matches = re.findall(pattern, text, re.IGNORECASE)
            keywords.extend(matches[:3])

        return ContentClassification(
            primary_type=primary[0],
            secondary_types=secondary,
            confidence=min(0.95, primary[1]),
            keywords=list(set(keywords))[:10],
        )

    def _extract_entities(self, text: str) -> list[DetectedEntity]:
        """Extract entities from transcription."""
        entities = []

        for entity_type, pattern in VOICE_ENTITY_PATTERNS.items():
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append(
                    DetectedEntity(
                        entity_type=entity_type,
                        value=match.group(),
                        confidence=0.75,  # Lower confidence for voice
                        start_pos=match.start(),
                        end_pos=match.end(),
                    )
                )

        return entities

    def _detect_scam_indicators(self, text: str) -> list[ScamIndicator]:
        """Detect scam indicators in transcription."""
        indicators = []

        for indicator_type, config in VOICE_SCAM_PATTERNS.items():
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

        # Voice scams are often more direct, so weight higher
        total_severity = 0.0
        for i, indicator in enumerate(sorted(indicators, key=lambda x: x.severity, reverse=True)):
            weight = 1.0 / (i + 1)
            total_severity += indicator.severity * weight * 1.1  # Slight boost for voice

        return min(1.0, total_severity / 2.0)

    def _detect_urgency(self, text: str) -> UrgencyLevel:
        """Detect urgency level from transcription."""
        text_lower = text.lower()

        for level in [UrgencyLevel.HIGH, UrgencyLevel.MEDIUM, UrgencyLevel.LOW]:
            for keyword in VOICE_URGENCY_KEYWORDS[level]:
                if keyword in text_lower:
                    return level

        # Voice messages are inherently more urgent than text
        if len(text.split()) > 5:
            return UrgencyLevel.LOW

        return UrgencyLevel.NONE

    def _generate_summary(
        self,
        transcription: TranscriptionResult,
        classification: ContentClassification,
        scam_indicators: list[ScamIndicator],
        urgency: UrgencyLevel,
    ) -> str:
        """Generate a brief summary of the voice content."""
        parts = []

        if not transcription.has_speech:
            if transcription.duration_seconds > 0:
                return f"Voice note ({transcription.duration_seconds:.0f}s) with no detectable speech"
            return "Voice note with no detectable speech"

        # Content type
        type_desc = classification.primary_type.value.replace("_", " ").title()
        parts.append(f"{type_desc} voice message")

        # Duration
        if transcription.duration_seconds > 0:
            parts.append(f"({transcription.duration_seconds:.0f}s)")

        # Language
        lang = transcription.language.value
        if lang != "unknown":
            parts.append(f"in {lang.upper()}")

        # Scam warning
        if scam_indicators:
            parts.append(f"- {len(scam_indicators)} scam indicator(s) detected")

        # Urgency
        if urgency != UrgencyLevel.NONE:
            parts.append(f"[{urgency.value} urgency]")

        return " ".join(parts)

    def clear_cache(self) -> None:
        """Clear the result cache."""
        if self._cache:
            self._cache._cache.clear()
            logger.info("Voice processor cache cleared")


# Module-level singleton
_default_processor: Optional[VoiceProcessor] = None


def get_voice_processor() -> VoiceProcessor:
    """Get the default voice processor singleton."""
    global _default_processor
    if _default_processor is None:
        _default_processor = VoiceProcessor()
    return _default_processor


def process_voice_note(audio_path: Path, voice_note_id: str = "") -> VoiceAnalysisResult:
    """
    Convenience function to process a voice note.

    Args:
        audio_path: Path to the audio file
        voice_note_id: Optional voice note identifier

    Returns:
        VoiceAnalysisResult with analysis
    """
    return get_voice_processor().process(audio_path, voice_note_id)
