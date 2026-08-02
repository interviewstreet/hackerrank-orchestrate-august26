import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent.parent / "code"
sys.path.insert(0, str(CODE_DIR))

from media import cache as media_cache  # noqa: E402


def test_get_media_text_expected(monkeypatch):
    calls = {"n": 0}

    def fake_ocr(path):
        calls["n"] += 1
        return "hello world"

    monkeypatch.setattr(media_cache.ocr, "extract_text_from_image", fake_ocr)
    c = {}
    text1 = media_cache.get_media_text("image", "img_test_1", "images/img_test_1.jpg", cache=c)
    text2 = media_cache.get_media_text("image", "img_test_1", "images/img_test_1.jpg", cache=c)
    assert text1 == "hello world"
    assert text2 == "hello world"
    assert calls["n"] == 1  # second call served from cache, not recomputed


def test_get_media_text_no_file_path_edge():
    c = {}
    text = media_cache.get_media_text("image", "img_missing", None, cache=c)
    assert text == ""


def test_get_media_text_unknown_media_type_failure():
    c = {}
    text = media_cache.get_media_text("pdf", "doc_1", "docs/doc_1.pdf", cache=c)
    assert text == ""
