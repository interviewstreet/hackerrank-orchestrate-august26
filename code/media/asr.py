"""Voice note -> text via faster-whisper. Loads the model once and reuses it.
Degrades gracefully (returns "") on short/silent/corrupt clips or if
faster-whisper isn't installed, so the rest of the pipeline can still run on
sender/context metadata alone for voice messages.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

_MODEL = None
_MODEL_LOAD_FAILED = False


def _get_model():
    global _MODEL, _MODEL_LOAD_FAILED
    if _MODEL is not None or _MODEL_LOAD_FAILED:
        return _MODEL
    try:
        from faster_whisper import WhisperModel

        _MODEL = WhisperModel(config.WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
    except Exception:
        _MODEL_LOAD_FAILED = True
        _MODEL = None
    return _MODEL


def transcribe_voice_note(path: str) -> str:
    """Return a transcript for the voice note at `path`, or "" if it can't be
    transcribed (missing file, silent/too-short clip, or no ASR backend).
    """
    p = Path(path)
    if not p.exists():
        return ""
    model = _get_model()
    if model is None:
        return ""
    try:
        segments, _info = model.transcribe(str(p), beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text
    except Exception:
        return ""
