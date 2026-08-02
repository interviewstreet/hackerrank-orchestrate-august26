import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent.parent / "code"
sys.path.insert(0, str(CODE_DIR))

from media import ocr  # noqa: E402

MEDIA_DIR = CODE_DIR.parent / "dataset" / "media" / "images"


def test_extract_text_from_image_expected():
    images = sorted(MEDIA_DIR.glob("*.jpg"))
    assert images, "expected at least one sample image in dataset/media/images"
    text = ocr.extract_text_from_image(str(images[0]))
    assert isinstance(text, str)


def test_extract_text_from_image_corrupt_edge(tmp_path):
    bad_file = tmp_path / "corrupt.jpg"
    bad_file.write_bytes(b"not a real image")
    text = ocr.extract_text_from_image(str(bad_file))
    assert text == ""


def test_extract_text_from_image_missing_file_failure():
    text = ocr.extract_text_from_image("/nonexistent/path/does_not_exist.jpg")
    assert text == ""
