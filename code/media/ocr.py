"""Image -> text via pytesseract. Degrades gracefully on unreadable/corrupt
files or a missing Tesseract binary — never raises out of this module.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

_TESSERACT_CHECKED = False
_TESSERACT_AVAILABLE = False


def _ensure_tesseract():
    global _TESSERACT_CHECKED, _TESSERACT_AVAILABLE
    if _TESSERACT_CHECKED:
        return _TESSERACT_AVAILABLE
    _TESSERACT_CHECKED = True
    try:
        import pytesseract

        if config.TESSERACT_CMD:
            pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
        pytesseract.get_tesseract_version()
        _TESSERACT_AVAILABLE = True
    except Exception:
        _TESSERACT_AVAILABLE = False
    return _TESSERACT_AVAILABLE


def extract_text_from_image(path: str) -> str:
    """Return OCR'd text from an image file, or "" if unreadable/unavailable."""
    p = Path(path)
    if not p.exists():
        return ""
    if not _ensure_tesseract():
        return ""
    try:
        import pytesseract
        from PIL import Image, UnidentifiedImageError

        try:
            img = Image.open(p)
            img.load()
        except (UnidentifiedImageError, OSError):
            return ""
        text = pytesseract.image_to_string(img)
        return text.strip()
    except Exception:
        # Never let a bad/corrupt image crash the pipeline.
        return ""
