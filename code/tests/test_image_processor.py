"""
Tests for Image Processor

Tests OCR, content classification, scam detection, and entity extraction
for image processing.
"""

import re
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from code.media.image_processor import (
    ImageProcessor,
    CONTENT_PATTERNS,
    ENTITY_PATTERNS,
    SCAM_PATTERNS,
)
from code.media.models import (
    DetectedLanguage,
    ImageAnalysisResult,
    MediaContentType,
    OCRResult,
    UrgencyLevel,
)
from code.media.ocr import FallbackOCRBackend, OCREngine


class TestContentPatterns:
    """Test content classification patterns."""

    def test_promotion_patterns(self):
        """Test promotion keyword detection."""
        patterns = [re.compile(p, re.IGNORECASE) for p in CONTENT_PATTERNS[MediaContentType.PROMOTION]]
        test_texts = [
            "50% OFF on all products",
            "BIG SALE this weekend",
            "Limited time DISCOUNT",
            "FREE shipping on orders",
            "CASHBACK offer available",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should match promotion: {text}"

    def test_payment_patterns(self):
        """Test payment keyword detection."""
        patterns = [re.compile(p, re.IGNORECASE) for p in CONTENT_PATTERNS[MediaContentType.PAYMENT]]
        test_texts = [
            "Pay using UPI",
            "Payment received",
            "Invoice attached",
            "Transaction complete",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should match payment: {text}"

    def test_event_patterns(self):
        """Test event keyword detection."""
        patterns = [re.compile(p, re.IGNORECASE) for p in CONTENT_PATTERNS[MediaContentType.EVENT]]
        test_texts = [
            "You are invited to the wedding",
            "Register now for the event",
            "RSVP by Friday",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should match event: {text}"


class TestScamPatterns:
    """Test scam detection patterns."""

    def test_otp_scam_patterns(self):
        """Test OTP-related scam detection."""
        patterns = [re.compile(p, re.IGNORECASE) for p in SCAM_PATTERNS["otp_request"]["patterns"]]
        test_texts = [
            "Please share the OTP you received",
            "Verify your account with OTP",
            "Enter your PIN to continue",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should detect OTP scam: {text}"

    def test_account_threat_patterns(self):
        """Test account threat detection."""
        patterns = [re.compile(p, re.IGNORECASE) for p in SCAM_PATTERNS["account_threat"]["patterns"]]
        test_texts = [
            "Your account will be blocked",
            "Account suspended due to violation",
            "Unauthorized access detected",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should detect account threat: {text}"

    def test_urgency_pressure_patterns(self):
        """Test urgency pressure detection."""
        patterns = [re.compile(p, re.IGNORECASE) for p in SCAM_PATTERNS["urgency_pressure"]["patterns"]]
        test_texts = [
            "ACT NOW before it expires",
            "Last chance to claim",
            "Expires in 24 hours",
            "Hurry before it's gone",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should detect urgency pressure: {text}"

    def test_payment_fraud_patterns(self):
        """Test payment fraud detection."""
        patterns = [re.compile(p, re.IGNORECASE) for p in SCAM_PATTERNS["payment_fraud"]["patterns"]]
        test_texts = [
            "Transfer money to account",
            "Payment failed, retry now",
            "Pay immediately to proceed",
        ]
        for text in test_texts:
            matched = any(p.search(text) for p in patterns)
            assert matched, f"Should detect payment fraud: {text}"


class TestEntityPatterns:
    """Test entity extraction patterns."""

    def test_phone_pattern(self):
        """Test phone number extraction."""
        pattern = re.compile(ENTITY_PATTERNS["phone"])
        test_numbers = [
            "+91 9876543210",
            "9876543210",
            "+919876543210",
        ]
        for number in test_numbers:
            assert pattern.search(number), f"Should match phone: {number}"

    def test_email_pattern(self):
        """Test email extraction."""
        pattern = re.compile(ENTITY_PATTERNS["email"], re.IGNORECASE)
        test_emails = [
            "test@example.com",
            "user.name@domain.co.in",
            "support@company.org",
        ]
        for email in test_emails:
            assert pattern.search(email), f"Should match email: {email}"

    def test_upi_pattern(self):
        """Test UPI ID extraction."""
        pattern = re.compile(ENTITY_PATTERNS["upi"])
        test_upis = [
            "user@paytm",
            "shop@upi",
            "name@ybl",
        ]
        for upi in test_upis:
            assert pattern.search(upi), f"Should match UPI: {upi}"

    def test_pan_pattern(self):
        """Test PAN card extraction."""
        pattern = re.compile(ENTITY_PATTERNS["pan"])
        test_pans = [
            "ABCDE1234F",
            "ZYXWV9876A",
        ]
        for pan in test_pans:
            assert pattern.search(pan), f"Should match PAN: {pan}"

    def test_aadhaar_pattern(self):
        """Test Aadhaar number extraction."""
        pattern = re.compile(ENTITY_PATTERNS["aadhaar"])
        test_numbers = [
            "1234 5678 9012",
            "123456789012",
        ]
        for num in test_numbers:
            assert pattern.search(num), f"Should match Aadhaar: {num}"


class TestImageProcessor:
    """Test ImageProcessor class."""

    @pytest.fixture
    def processor(self):
        """Create a test processor with fallback OCR."""
        return ImageProcessor(enable_cache=False)

    def test_processor_initialization(self, processor):
        """Test processor initializes correctly."""
        assert processor is not None

    def test_classify_content_promotion(self, processor):
        """Test promotion content classification."""
        classification = processor._classify_content(
            "50% OFF SALE! Limited time DISCOUNT available now"
        )
        assert classification.primary_type == MediaContentType.PROMOTION
        assert classification.confidence > 0

    def test_classify_content_payment(self, processor):
        """Test payment content classification."""
        classification = processor._classify_content(
            "Payment Invoice #12345. UPI Transaction successful."
        )
        assert classification.primary_type == MediaContentType.PAYMENT

    def test_classify_content_event(self, processor):
        """Test event content classification."""
        classification = processor._classify_content(
            "You are cordially invited to the wedding ceremony. Please RSVP."
        )
        assert classification.primary_type == MediaContentType.EVENT

    def test_classify_content_unknown(self, processor):
        """Test unknown content classification."""
        classification = processor._classify_content(
            "Random text without clear category"
        )
        assert classification.primary_type == MediaContentType.UNKNOWN

    def test_detect_scam_indicators_otp(self, processor):
        """Test OTP scam indicator detection."""
        indicators = processor._detect_scam_indicators(
            "Please share the OTP you received on your phone"
        )
        assert len(indicators) > 0
        assert any("otp" in i.indicator_type.lower() for i in indicators)

    def test_detect_scam_indicators_account_threat(self, processor):
        """Test account threat indicator detection."""
        indicators = processor._detect_scam_indicators(
            "Your bank account will be blocked immediately"
        )
        assert len(indicators) > 0

    def test_detect_scam_indicators_clean_text(self, processor):
        """Test clean text has no scam indicators."""
        indicators = processor._detect_scam_indicators(
            "Hello, how are you doing today?"
        )
        assert len(indicators) == 0

    def test_calculate_scam_score(self, processor):
        """Test scam score calculation."""
        from code.media.models import ScamIndicator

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
        """Test phone number extraction."""
        entities = processor._extract_entities(
            "Call me at +91 9876543210 for details"
        )
        phone_entities = [e for e in entities if e.entity_type == "phone"]
        assert len(phone_entities) > 0

    def test_extract_entities_email(self, processor):
        """Test email extraction."""
        entities = processor._extract_entities(
            "Contact us at support@example.com"
        )
        email_entities = [e for e in entities if e.entity_type == "email"]
        assert len(email_entities) > 0

    def test_extract_entities_upi(self, processor):
        """Test UPI ID extraction."""
        entities = processor._extract_entities(
            "Pay to merchant@paytm for quick checkout"
        )
        upi_entities = [e for e in entities if e.entity_type == "upi"]
        assert len(upi_entities) > 0

    def test_extract_entities_multiple(self, processor):
        """Test multiple entity extraction."""
        entities = processor._extract_entities(
            "Call +91 9876543210 or email test@example.com. UPI: shop@upi"
        )
        assert len(entities) >= 3

    def test_detect_urgency_high(self, processor):
        """Test high urgency detection."""
        urgency = processor._detect_urgency(
            "URGENT! ACT NOW or your account will be blocked"
        )
        assert urgency in [UrgencyLevel.HIGH, UrgencyLevel.MEDIUM]

    def test_detect_urgency_none(self, processor):
        """Test no urgency for normal text."""
        urgency = processor._detect_urgency(
            "Here is the document you requested"
        )
        assert urgency in [UrgencyLevel.LOW, UrgencyLevel.NONE]

    def test_caching_enabled(self):
        """Test caching when enabled."""
        processor = ImageProcessor(enable_cache=True)
        assert processor._cache is not None

    def test_caching_disabled(self):
        """Test no caching when disabled."""
        processor = ImageProcessor(enable_cache=False)
        assert processor._cache is None


class TestImageProcessorIntegration:
    """Integration tests for ImageProcessor."""

    @pytest.fixture
    def processor(self):
        """Create test processor."""
        return ImageProcessor(enable_cache=False)

    def test_process_nonexistent_file(self, processor, tmp_path):
        """Test processing non-existent file."""
        result = processor.process(
            tmp_path / "nonexistent.jpg",
            "test_image"
        )
        assert result.image_id == "test_image"
        assert result.ocr_result.error is not None or not result.ocr_result.has_text

    def test_process_returns_image_analysis_result(self, processor, tmp_path):
        """Test that process returns ImageAnalysisResult."""
        # Create a simple test file
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image data")

        result = processor.process(test_file, "test_id")
        assert isinstance(result, ImageAnalysisResult)
        assert result.image_id == "test_id"
        assert result.file_path == str(test_file)


class TestScamScoreCalculation:
    """Test scam score calculations."""

    @pytest.fixture
    def processor(self):
        """Create test processor."""
        return ImageProcessor(enable_cache=False)

    def test_multiple_scam_indicators_increase_score(self, processor):
        """Test that multiple indicators result in higher score."""
        text = (
            "URGENT! Your account will be blocked. "
            "Share OTP immediately. ACT NOW before it's too late!"
        )
        indicators = processor._detect_scam_indicators(text)
        score = processor._calculate_scam_score(indicators)
        assert len(indicators) > 1
        assert score > 0.3

    def test_lottery_scam_detection(self, processor):
        """Test lottery/prize scam detection."""
        indicators = processor._detect_scam_indicators(
            "Congratulations! You won 10 lakh rupees! Claim your prize now!"
        )
        score = processor._calculate_scam_score(indicators)
        assert len(indicators) > 0
        assert score > 0
