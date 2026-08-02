from openai_media_provider import _parse_image_response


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
