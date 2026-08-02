"""
Tests for Media Agents

Tests the ImageAgent, VoiceAgent, and unified MediaAgent classes.
"""

import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from code.agents.image_agent import (
    ImageAgent,
    analyze_image,
    get_image_agent,
)
from code.agents.voice_agent import (
    VoiceAgent,
    analyze_voice_note,
    get_voice_agent,
)
from code.agents.media_agent import (
    MediaAgent,
    analyze_media,
    get_media_agent,
    IMAGE_EXTENSIONS,
    AUDIO_EXTENSIONS,
)
from code.media.models import (
    DetectedLanguage,
    ImageAnalysisResult,
    MediaAnalysisResult,
    MediaContentType,
    OCRResult,
    TranscriptionResult,
    VoiceAnalysisResult,
)


class TestImageAgent:
    """Test ImageAgent class."""

    @pytest.fixture
    def agent(self):
        """Create a test ImageAgent."""
        return ImageAgent(enable_cache=False)

    def test_agent_initialization(self, agent):
        """Test agent initializes correctly."""
        assert agent is not None
        assert agent.media_path.name == "images"

    def test_analyze_nonexistent_file(self, agent, tmp_path):
        """Test analyzing non-existent file."""
        result = agent.analyze(tmp_path / "nonexistent.jpg", "test_id")
        assert isinstance(result, ImageAnalysisResult)
        assert result.image_id == "test_id"

    def test_analyze_returns_image_result(self, agent, tmp_path):
        """Test analyze returns ImageAnalysisResult."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        result = agent.analyze(test_file)
        assert isinstance(result, ImageAnalysisResult)

    def test_get_unified_result(self, agent, tmp_path):
        """Test unified result conversion."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        result = agent.get_unified_result(test_file)
        assert isinstance(result, MediaAnalysisResult)
        assert result.media_type == "image"

    def test_batch_analyze(self, agent, tmp_path):
        """Test batch analysis."""
        files = []
        for i in range(3):
            f = tmp_path / f"test_{i}.jpg"
            f.write_bytes(b"fake image")
            files.append(f)

        results = agent.batch_analyze(files)
        assert len(results) == 3
        assert all(isinstance(r, ImageAnalysisResult) for r in results)

    def test_is_suspicious(self, agent, tmp_path):
        """Test suspicious check."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        result = agent.is_suspicious(test_file)
        assert isinstance(result, bool)

    def test_extract_text(self, agent, tmp_path):
        """Test text extraction."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        text = agent.extract_text(test_file)
        assert isinstance(text, str)

    def test_clear_cache(self, agent):
        """Test cache clearing."""
        agent.clear_cache()  # Should not raise

    def test_analyze_by_filename(self, agent):
        """Test analyze by filename method exists."""
        # This will fail to find the file but should not raise
        result = agent.analyze_by_filename("nonexistent.jpg")
        assert isinstance(result, ImageAnalysisResult)


class TestVoiceAgent:
    """Test VoiceAgent class."""

    @pytest.fixture
    def agent(self):
        """Create a test VoiceAgent."""
        return VoiceAgent(enable_cache=False)

    def test_agent_initialization(self, agent):
        """Test agent initializes correctly."""
        assert agent is not None
        assert agent.media_path.name == "audio"

    def test_analyze_nonexistent_file(self, agent, tmp_path):
        """Test analyzing non-existent file."""
        result = agent.analyze(tmp_path / "nonexistent.m4a", "test_id")
        assert isinstance(result, VoiceAnalysisResult)
        assert result.voice_note_id == "test_id"

    def test_analyze_returns_voice_result(self, agent, tmp_path):
        """Test analyze returns VoiceAnalysisResult."""
        test_file = tmp_path / "test.m4a"
        test_file.write_bytes(b"fake audio")

        result = agent.analyze(test_file)
        assert isinstance(result, VoiceAnalysisResult)

    def test_get_unified_result(self, agent, tmp_path):
        """Test unified result conversion."""
        test_file = tmp_path / "test.m4a"
        test_file.write_bytes(b"fake audio")

        result = agent.get_unified_result(test_file)
        assert isinstance(result, MediaAnalysisResult)
        assert result.media_type == "voice"

    def test_batch_analyze(self, agent, tmp_path):
        """Test batch analysis."""
        files = []
        for i in range(3):
            f = tmp_path / f"test_{i}.m4a"
            f.write_bytes(b"fake audio")
            files.append(f)

        results = agent.batch_analyze(files)
        assert len(results) == 3
        assert all(isinstance(r, VoiceAnalysisResult) for r in results)

    def test_is_suspicious(self, agent, tmp_path):
        """Test suspicious check."""
        test_file = tmp_path / "test.m4a"
        test_file.write_bytes(b"fake audio")

        result = agent.is_suspicious(test_file)
        assert isinstance(result, bool)

    def test_transcribe(self, agent, tmp_path):
        """Test transcription."""
        test_file = tmp_path / "test.m4a"
        test_file.write_bytes(b"fake audio")

        text = agent.transcribe(test_file)
        assert isinstance(text, str)

    def test_get_duration(self, agent, tmp_path):
        """Test duration retrieval."""
        test_file = tmp_path / "test.m4a"
        test_file.write_bytes(b"fake audio")

        duration = agent.get_duration(test_file)
        assert isinstance(duration, float)
        assert duration >= 0

    def test_clear_cache(self, agent):
        """Test cache clearing."""
        agent.clear_cache()  # Should not raise


class TestMediaAgent:
    """Test unified MediaAgent class."""

    @pytest.fixture
    def agent(self):
        """Create a test MediaAgent."""
        return MediaAgent(enable_cache=False)

    def test_agent_initialization(self, agent):
        """Test agent initializes correctly."""
        assert agent is not None
        assert agent.image_agent is not None
        assert agent.voice_agent is not None

    def test_analyze_image(self, agent, tmp_path):
        """Test image analysis through unified agent."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        result = agent.analyze(test_file)
        assert isinstance(result, MediaAnalysisResult)
        assert result.media_type == "image"

    def test_analyze_voice(self, agent, tmp_path):
        """Test voice analysis through unified agent."""
        test_file = tmp_path / "test.m4a"
        test_file.write_bytes(b"fake audio")

        result = agent.analyze(test_file)
        assert isinstance(result, MediaAnalysisResult)
        assert result.media_type == "voice"

    def test_analyze_with_type_hint(self, agent, tmp_path):
        """Test analysis with explicit type hint."""
        test_file = tmp_path / "test.bin"
        test_file.write_bytes(b"fake data")

        result = agent.analyze(test_file, media_type="image")
        assert result.media_type == "image"

    def test_analyze_unknown_type(self, agent, tmp_path):
        """Test analysis of unknown media type."""
        test_file = tmp_path / "test.xyz"
        test_file.write_bytes(b"fake data")

        result = agent.analyze(test_file)
        assert result.media_type == "unknown"
        assert result.error is not None

    def test_analyze_image_method(self, agent, tmp_path):
        """Test explicit image analysis method."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        result = agent.analyze_image(test_file)
        assert result.media_type == "image"

    def test_analyze_voice_method(self, agent, tmp_path):
        """Test explicit voice analysis method."""
        test_file = tmp_path / "test.m4a"
        test_file.write_bytes(b"fake audio")

        result = agent.analyze_voice(test_file)
        assert result.media_type == "voice"

    def test_batch_analyze(self, agent, tmp_path):
        """Test batch analysis of mixed media."""
        files = []

        # Create image files
        for i in range(2):
            f = tmp_path / f"img_{i}.jpg"
            f.write_bytes(b"fake image")
            files.append(f)

        # Create audio files
        for i in range(2):
            f = tmp_path / f"audio_{i}.m4a"
            f.write_bytes(b"fake audio")
            files.append(f)

        results = agent.batch_analyze(files)
        assert len(results) == 4
        assert all(isinstance(r, MediaAnalysisResult) for r in results)

        image_results = [r for r in results if r.media_type == "image"]
        voice_results = [r for r in results if r.media_type == "voice"]
        assert len(image_results) == 2
        assert len(voice_results) == 2

    def test_get_raw_image_result(self, agent, tmp_path):
        """Test getting raw ImageAnalysisResult."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        result = agent.get_raw_image_result(test_file)
        assert isinstance(result, ImageAnalysisResult)

    def test_get_raw_voice_result(self, agent, tmp_path):
        """Test getting raw VoiceAnalysisResult."""
        test_file = tmp_path / "test.m4a"
        test_file.write_bytes(b"fake audio")

        result = agent.get_raw_voice_result(test_file)
        assert isinstance(result, VoiceAnalysisResult)

    def test_is_suspicious(self, agent, tmp_path):
        """Test suspicious check."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        result = agent.is_suspicious(test_file)
        assert isinstance(result, bool)

    def test_extract_text(self, agent, tmp_path):
        """Test text extraction."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        text = agent.extract_text(test_file)
        assert isinstance(text, str)

    def test_get_entities(self, agent, tmp_path):
        """Test entity extraction."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        entities = agent.get_entities(test_file)
        assert isinstance(entities, list)

    def test_get_scam_score(self, agent, tmp_path):
        """Test scam score retrieval."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        score = agent.get_scam_score(test_file)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_clear_cache(self, agent):
        """Test clearing all caches."""
        agent.clear_cache()  # Should not raise

    def test_get_statistics(self, agent):
        """Test getting statistics."""
        stats = agent.get_statistics()
        assert "image_agent" in stats
        assert "voice_agent" in stats


class TestMediaTypeDetection:
    """Test media type detection."""

    def test_image_extensions(self):
        """Test all image extensions are recognized."""
        expected = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}
        assert IMAGE_EXTENSIONS == expected

    def test_audio_extensions(self):
        """Test all audio extensions are recognized."""
        expected = {".m4a", ".mp3", ".wav", ".ogg", ".opus", ".aac", ".flac"}
        assert AUDIO_EXTENSIONS == expected

    @pytest.fixture
    def agent(self):
        """Create test agent."""
        return MediaAgent(enable_cache=False)

    def test_detect_image_types(self, agent):
        """Test image type detection."""
        for ext in IMAGE_EXTENSIONS:
            path = Path(f"test{ext}")
            detected = agent._detect_media_type(path)
            assert detected == "image", f"Failed for {ext}"

    def test_detect_audio_types(self, agent):
        """Test audio type detection."""
        for ext in AUDIO_EXTENSIONS:
            path = Path(f"test{ext}")
            detected = agent._detect_media_type(path)
            assert detected == "voice", f"Failed for {ext}"

    def test_detect_unknown_type(self, agent):
        """Test unknown type detection."""
        path = Path("test.xyz")
        detected = agent._detect_media_type(path)
        assert detected == "unknown"


class TestConvenienceFunctions:
    """Test module-level convenience functions."""

    def test_get_image_agent_singleton(self):
        """Test image agent singleton."""
        agent1 = get_image_agent()
        agent2 = get_image_agent()
        assert agent1 is agent2

    def test_get_voice_agent_singleton(self):
        """Test voice agent singleton."""
        agent1 = get_voice_agent()
        agent2 = get_voice_agent()
        assert agent1 is agent2

    def test_get_media_agent_singleton(self):
        """Test media agent singleton."""
        agent1 = get_media_agent()
        agent2 = get_media_agent()
        assert agent1 is agent2

    def test_analyze_image_function(self, tmp_path):
        """Test analyze_image convenience function."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        result = analyze_image(test_file)
        assert isinstance(result, ImageAnalysisResult)

    def test_analyze_voice_note_function(self, tmp_path):
        """Test analyze_voice_note convenience function."""
        test_file = tmp_path / "test.m4a"
        test_file.write_bytes(b"fake audio")

        result = analyze_voice_note(test_file)
        assert isinstance(result, VoiceAnalysisResult)

    def test_analyze_media_function(self, tmp_path):
        """Test analyze_media convenience function."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        result = analyze_media(test_file)
        assert isinstance(result, MediaAnalysisResult)


class TestMediaAnalysisResultUnification:
    """Test unified MediaAnalysisResult structure."""

    @pytest.fixture
    def agent(self):
        """Create test agent."""
        return MediaAgent(enable_cache=False)

    def test_unified_result_has_required_fields(self, agent, tmp_path):
        """Test unified result has all required fields."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        result = agent.analyze(test_file)

        # Check all required fields exist
        assert hasattr(result, "media_type")
        assert hasattr(result, "extracted_text")
        assert hasattr(result, "summary")
        assert hasattr(result, "detected_entities")
        assert hasattr(result, "language")
        assert hasattr(result, "urgency_score")
        assert hasattr(result, "scam_score")
        assert hasattr(result, "confidence")

    def test_unified_result_types(self, agent, tmp_path):
        """Test unified result field types."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        result = agent.analyze(test_file)

        assert isinstance(result.media_type, str)
        assert isinstance(result.extracted_text, str)
        assert isinstance(result.summary, str)
        assert isinstance(result.detected_entities, list)
        assert isinstance(result.language, DetectedLanguage)
        assert isinstance(result.urgency_score, float)
        assert isinstance(result.scam_score, float)
        assert isinstance(result.confidence, float)

    def test_unified_result_score_ranges(self, agent, tmp_path):
        """Test unified result scores are in valid ranges."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"fake image")

        result = agent.analyze(test_file)

        assert 0.0 <= result.urgency_score <= 1.0
        assert 0.0 <= result.scam_score <= 1.0
        assert 0.0 <= result.confidence <= 1.0

    def test_image_to_unified_conversion(self):
        """Test ImageAnalysisResult to MediaAnalysisResult conversion."""
        image_result = ImageAnalysisResult(
            image_id="test_img",
            file_path="/path/to/image.jpg",
        )

        unified = MediaAnalysisResult.from_image_result(image_result)
        assert unified.media_id == "test_img"
        assert unified.media_type == "image"

    def test_voice_to_unified_conversion(self):
        """Test VoiceAnalysisResult to MediaAnalysisResult conversion."""
        voice_result = VoiceAnalysisResult(
            voice_note_id="test_voice",
            file_path="/path/to/audio.m4a",
        )

        unified = MediaAnalysisResult.from_voice_result(voice_result)
        assert unified.media_id == "test_voice"
        assert unified.media_type == "voice"
