from pathlib import Path

from openai_media_provider import (
    OpenAIMediaProvider,
    _detected_audio_suffix,
    _openai_error_detail,
    _parse_image_response,
    _prepared_audio_path,
    _response_text_and_detail,
)

DATASET = Path(__file__).resolve().parents[2] / "dataset"


def test_parse_image_response_accepts_json_fence() -> None:
    text, quality, details = _parse_image_response(
        '```json\n{"text":"Event starts at 6 PM","quality":0.91}\n```'
    )
    assert text == "Event starts at 6 PM"
    assert quality == 0.91
    assert details is not None


def test_parse_image_response_keeps_plain_text_fallback() -> None:
    text, quality, details = _parse_image_response("Poster advertises a weekend sale")
    assert text == "Poster advertises a weekend sale"
    assert quality == 0.70
    assert details is None


def test_response_text_falls_back_to_output_content() -> None:
    response = {
        "output_text": "",
        "status": "completed",
        "output": [
            {
                "content": [
                    {"type": "output_text", "text": '{"text":"Consent form","quality":0.9}'}
                ]
            }
        ],
    }
    text, detail = _response_text_and_detail(response)
    assert "Consent form" in text
    assert detail == "status=completed"


def test_empty_image_response_reports_incomplete_reason() -> None:
    response = {
        "output_text": "",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "usage": {"output_tokens_details": {"reasoning_tokens": 600}},
        "output": [],
    }
    text, detail = _response_text_and_detail(response)
    assert text == ""
    assert "status=incomplete" in detail
    assert "incomplete_reason=max_output_tokens" in detail
    assert "reasoning_tokens=600" in detail


def test_insufficient_quota_error_explains_api_billing_scope(monkeypatch) -> None:
    class QuotaError(Exception):
        code = "insufficient_quota"
        body = {"code": "insufficient_quota"}

    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj_test")
    monkeypatch.setenv("OPENAI_ORG_ID", "org_test")

    detail = _openai_error_detail(QuotaError("quota exceeded"))

    assert "API Platform organization" in detail
    assert "ChatGPT, Codex, or workspace credits do not fund API requests" in detail
    assert "project=proj_test" in detail
    assert "organization=org_test" in detail


def test_detects_real_container_when_dataset_suffix_is_wrong() -> None:
    audio_root = DATASET / "media" / "audio"
    assert _detected_audio_suffix(audio_root / "vn_001.mp3") == ".mp3"
    assert _detected_audio_suffix(audio_root / "vn_003.mp3") == ".m4a"
    assert _detected_audio_suffix(audio_root / "vn_005.mp3") == ".wav"


def test_prepared_audio_path_uses_detected_suffix() -> None:
    original = DATASET / "media" / "audio" / "vn_003.mp3"
    with _prepared_audio_path(original) as prepared:
        assert prepared.suffix == ".m4a"
        assert prepared.read_bytes() == original.read_bytes()
        assert prepared != original
    assert not prepared.exists()


def test_transcription_upload_uses_corrected_filename() -> None:
    class FakeTranscriptions:
        uploaded_name = ""

        def create(self, *, file, **request):
            self.uploaded_name = file.name
            return {"text": "This is a transcript."}

    class FakeAudio:
        def __init__(self) -> None:
            self.transcriptions = FakeTranscriptions()

    class FakeClient:
        def __init__(self) -> None:
            self.audio = FakeAudio()

    provider = OpenAIMediaProvider.__new__(OpenAIMediaProvider)
    provider.client = FakeClient()
    provider.transcription_model = "fake-transcription-model"
    provider.language = None

    output = provider.transcribe_audio(DATASET / "media" / "audio" / "vn_003.mp3")

    assert provider.client.audio.transcriptions.uploaded_name.endswith(".m4a")
    assert output.text == "This is a transcript."
