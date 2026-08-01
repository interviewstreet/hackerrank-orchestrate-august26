"""
Tests for Voice Processor

Tests transcription, content classification, scam detection, and entity
extraction for voice note processing.
"""

import re
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from code.media.voice_processor import (
    VoiceProcessor,
    VOICE_SCAM_PATTERNS,
    VOICE_CONTENT_PATTERNS,
    VOICE_ENTITY_PATTERNS,
)
from code.media.models import (
    DetectedLanguage,
    MediaContentType,
    ScamIndicator,
    TranscriptionResult,
    UrgencyLevel,
    VoiceAnalysisResult,
)
from code.media.transcription import FallbackTranscriptionBackend, TranscriptionEngine


class TestVoiceScamPatterns:
    """Test voice-specific scam detection patterns."""

    def test_otp_scam_patterns_english(self):
        """Test OTP scam detection in English."""
        patterns = [re.compile(p, re.IGNORECASE) for p in VOICE_SCAM_PATTERNS["otp_request"]["patterns"]]
        test_texts = [
            "Please tell me the OTP you received",
            "share your OTP code with me",
            "What is the OTP sent to your phone",
            "Give me the verification code",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should detect OTP scam: {text}"

    def test_otp_scam_patterns_hindi(self):
        """Test OTP scam detection in Hindi/Hinglish."""
        patterns = [re.compile(p, re.IGNORECASE) for p in VOICE_SCAM_PATTERNS["otp_request"]["patterns"]]
        test_texts = [
            "OTP batao jaldi",
            "apna OTP bolo",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should detect Hindi OTP scam: {text}"

    def test_account_threat_patterns(self):
        """Test account threat detection."""
        patterns = [re.compile(p, re.IGNORECASE) for p in VOICE_SCAM_PATTERNS["account_threat"]["patterns"]]
        test_texts = [
            "Your bank account has been compromised",
            "Account freeze ho jayega",
            "Your account will be blocked",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should detect account threat: {text}"

    def test_impersonation_patterns(self):
        """Test impersonation detection."""
        patterns = [re.compile(p, re.IGNORECASE) for p in VOICE_SCAM_PATTERNS["impersonation"]["patterns"]]
        test_texts = [
            "I am calling from RBI",
            "This is the bank manager",
            "I am from the IT department",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should detect impersonation: {text}"

    def test_urgency_pressure_patterns(self):
        """Test urgency pressure detection."""
        patterns = [re.compile(p, re.IGNORECASE) for p in VOICE_SCAM_PATTERNS["urgency_pressure"]["patterns"]]
        test_texts = [
            "You need to do this immediately",
            "Abhi turant karo",
            "Time is running out",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should detect urgency pressure: {text}"

    def test_payment_fraud_patterns(self):
        """Test payment fraud detection."""
        patterns = [re.compile(p, re.IGNORECASE) for p in VOICE_SCAM_PATTERNS["payment_fraud"]["patterns"]]
        test_texts = [
            "Transfer money to this account",
            "Paisa bhejo mere account mein",
            "Pay the processing fee",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should detect payment fraud: {text}"


class TestVoiceContentPatterns:
    """Test voice content classification patterns."""

    def test_payment_patterns(self):
        """Test payment content detection."""
        patterns = [re.compile(p, re.IGNORECASE) for p in VOICE_CONTENT_PATTERNS[MediaContentType.PAYMENT]]
        test_texts = [
            "I have sent the payment",
            "Please check your UPI",
            "Transaction is complete",
            "Money transfer done",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should match payment: {text}"

    def test_event_patterns(self):
        """Test event content detection."""
        patterns = [re.compile(p, re.IGNORECASE) for p in VOICE_CONTENT_PATTERNS[MediaContentType.EVENT]]
        test_texts = [
            "Are you coming to the wedding",
            "Don't forget the meeting",
            "Party is at 7pm",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should match event: {text}"


class TestVoiceEntityPatterns:
    """Test voice entity extraction patterns."""

    def test_phone_patterns(self):
        """Test phone number extraction from speech."""
        pattern = re.compile(VOICE_ENTITY_PATTERNS["phone"], re.IGNORECASE)
        test_texts = [
            "nine eight seven six five four three two one zero",
            "call me at 9876543210",
            "+91 9876543210",
        ]
        for text in test_texts:
            assert pattern.search(text), f"Should match phone: {text}"

    def test_otp_patterns(self):
        """Test OTP extraction from speech."""
        pattern = re.compile(VOICE_ENTITY_PATTERNS["otp"], re.IGNORECASE)
        test_texts = [
            "the OTP is one two three four five six",
            "verification code 123456",
            "pin 456789",
        ]
        for text in test_texts:
            assert pattern.search(text), f"Should match OTP: {text}"


class TestVoiceProcessor:
    """Test VoiceProcessor class."""

    @pytest.fixture
    def processor(self):
        """Create a test processor with fallback transcription."""
        return VoiceProcessor(enable_cache=False)

    def test_processor_initialization(self, processor):
        """Test processor initializes correctly."""
        assert processor is not None

    def test_classify_content_payment(self, processor):
        """Test payment content classification."""
        classification = processor._classify_content(
            "I have sent the payment through UPI. Please check."
        )
        assert classification.primary_type == MediaContentType.PAYMENT

    def test_classify_content_event(self, processor):
        """Test event content classification."""
        classification = processor._classify_content(
            "Don't forget about the meeting tomorrow at 5pm."
        )
        assert classification.primary_type == MediaContentType.EVENT

    def test_classify_content_personal(self, processor):
        """Test personal content classification."""
        classification = processor._classify_content(
            "Hello, how are you doing today? I miss you."
        )
        assert classification.primary_type == MediaContentType.PERSONAL

    def test_detect_scam_indicators_otp(self, processor):
        """Test OTP scam indicator detection in voice."""
        indicators = processor._detect_scam_indicators(
            "Please tell me the OTP you received on your phone"
        )
        assert len(indicators) > 0

    def test_detect_scam_indicators_hinglish(self, processor):
        """Test scam indicator detection in Hinglish."""
        indicators = processor._detect_scam_indicators(
            "Apna OTP batao jaldi, nahi to account band ho jayega"
        )
        assert len(indicators) > 0

    def test_detect_scam_indicators_impersonation(self, processor):
        """Test impersonation indicator detection."""
        indicators = processor._detect_scam_indicators(
            "I am calling from the Reserve Bank of India regarding your account"
        )
        assert len(indicators) > 0

    def test_detect_scam_indicators_clean_text(self, processor):
        """Test clean text has no scam indicators."""
        indicators = processor._detect_scam_indicators(
            "Hi, I just wanted to check if you are free for dinner tonight"
        )
        assert len(indicators) == 0

    def test_calculate_scam_score(self, processor):
        """Test scam score calculation."""
        indicators = [
            ScamIndicator(
                indicator_type="otp_request",
                description="OTP request",
                severity=0.8,
            ),
            ScamIndicator(
                indicator_type="urgency",
                description="Urgency",
                severity=0.5,
            ),
        ]
        score = processor._calculate_scam_score(indicators)
        assert 0.0 < score <= 1.0

    def test_calculate_scam_score_empty(self, processor):
        """Test scam score with no indicators."""
        score = processor._calculate_scam_score([])
        assert score == 0.0

    def test_extract_entities_phone(self, processor):
        """Test phone number extraction from speech."""
        entities = processor._extract_entities(
            "My number is nine eight seven six five four three two one zero"
        )
        phone_entities = [e for e in entities if e.entity_type == "phone"]
        assert len(phone_entities) > 0

    def test_extract_entities_otp(self, processor):
        """Test OTP extraction from speech."""
        entities = processor._extract_entities(
            "The OTP is one two three four five six"
        )
        otp_entities = [e for e in entities if e.entity_type == "otp"]
        assert len(otp_entities) > 0

    def test_detect_urgency_high(self, processor):
        """Test high urgency detection in voice."""
        urgency = processor._detect_urgency(
            "You need to do this immediately or your account will be blocked"
        )
        assert urgency in [UrgencyLevel.HIGH, UrgencyLevel.MEDIUM]

    def test_detect_urgency_low(self, processor):
        """Test low urgency for casual voice note."""
        urgency = processor._detect_urgency(
            "Hey, just checking in. Call me when you are free."
        )
        assert urgency in [UrgencyLevel.LOW, UrgencyLevel.NONE]


class TestVoiceProcessorIntegration:
    """Integration tests for VoiceProcessor."""

    @pytest.fixture
    def processor(self):
        """Create test processor."""
        return VoiceProcessor(enable_cache=False)

    def test_process_nonexistent_file(self, processor, tmp_path):
        """Test processing non-existent file."""
        result = processor.process(
            tmp_path / "nonexistent.m4a",
            "test_voice"
        )
        assert result.voice_note_id == "test_voice"
        # Either has error or no speech
        assert (
            result.transcription.error is not None
            or not result.transcription.has_speech
        )

    def test_process_returns_voice_analysis_result(self, processor, tmp_path):
        """Test that process returns VoiceAnalysisResult."""
        # Create a dummy test file
        test_file = tmp_path / "test.m4a"
        test_file.write_bytes(b"fake audio data")

        result = processor.process(test_file, "test_id")
        assert isinstance(result, VoiceAnalysisResult)
        assert result.voice_note_id == "test_id"
        assert result.file_path == str(test_file)


class TestVoiceScamScoreCalculation:
    """Test voice scam score calculations."""

    @pytest.fixture
    def processor(self):
        """Create test processor."""
        return VoiceProcessor(enable_cache=False)

    def test_multiple_scam_indicators_increase_score(self, processor):
        """Test that multiple indicators result in higher score."""
        text = (
            "I am calling from the bank. Your account will be blocked. "
            "Share your OTP immediately. Do it now or you will lose everything."
        )
        indicators = processor._detect_scam_indicators(text)
        score = processor._calculate_scam_score(indicators)
        assert len(indicators) > 2
        assert score > 0.4

    def test_combined_english_hindi_scam(self, processor):
        """Test scam detection across languages."""
        text = (
            "This is from police department. Apna OTP batao. "
            "Nahi to account freeze ho jayega. Act immediately."
        )
        indicators = processor._detect_scam_indicators(text)
        score = processor._calculate_scam_score(indicators)
        assert len(indicators) > 0
        assert score > 0.3


class TestVoiceLanguageDetection:
    """Test language detection in voice content."""

    @pytest.fixture
    def processor(self):
        """Create test processor."""
        return VoiceProcessor(enable_cache=False)

    def test_hinglish_detection(self, processor):
        """Test Hinglish content is properly handled."""
        # The processor should handle Hinglish scam patterns
        indicators = processor._detect_scam_indicators(
            "Bhai OTP batao jaldi, account band ho jayega"
        )
        assert len(indicators) > 0

    def test_pure_hindi_detection(self, processor):
        """Test pure Hindi content detection."""
        indicators = processor._detect_scam_indicators(
            "Apna khata band ho jayega turant"
        )
        assert len(indicators) > 0
