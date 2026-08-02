"""On-disk JSON cache for OCR/ASR output, keyed by media_id, so repeated runs
don't re-run the (slow) OCR/ASR models.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from media import ocr, asr  # noqa: E402


def _load_cache() -> dict:
    if config.CACHE_FILE.exists():
        try:
            return json.loads(config.CACHE_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    config.CACHE_FILE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def get_media_text(
    media_type: str,
    media_id: str,
    file_path: Optional[str],
    rebuild: bool = False,
    cache: Optional[dict] = None,
) -> str:
    """Return cached OCR/ASR text for `media_id`, computing + caching it if
    missing (or if `rebuild` is True). `cache` may be passed in to batch many
    lookups without re-reading/writing the file each time; caller must persist
    it afterward (see `persist`).
    """
    owns_cache = cache is None
    if cache is None:
        cache = _load_cache()

    key = f"{media_type}:{media_id}"
    if not rebuild and key in cache:
        return cache[key]

    if not file_path:
        text = ""
    else:
        full_path = str(config.DATASET_DIR / file_path) if not Path(file_path).is_absolute() else file_path
        if media_type == "image":
            text = ocr.extract_text_from_image(full_path)
        elif media_type == "voice":
            text = asr.transcribe_voice_note(full_path)
        else:
            text = ""

    cache[key] = text
    if owns_cache:
        _save_cache(cache)
    return text


def load_cache() -> dict:
    return _load_cache()


def persist(cache: dict) -> None:
    _save_cache(cache)
