from openai_media_provider import _openai_error_detail, _parse_image_response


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
