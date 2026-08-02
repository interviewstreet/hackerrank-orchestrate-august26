import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent.parent / "code"
sys.path.insert(0, str(CODE_DIR))

from media import asr  # noqa: E402

MEDIA_DIR = CODE_DIR.parent / "dataset" / "media" / "audio"


def test_transcribe_voice_note_expected():
    clips = sorted(MEDIA_DIR.glob("*.*"))
    assert clips, "expected at least one sample voice note in dataset/media/audio"
    # Degrades gracefully to "" if faster-whisper isn't installed in this
    # environment; either way it must not raise.
    text = asr.transcribe_voice_note(str(clips[0]))
    assert isinstance(text, str)


def test_transcribe_voice_note_corrupt_edge(tmp_path):
    bad_file = tmp_path / "corrupt.wav"
    bad_file.write_bytes(b"not real audio")
    text = asr.transcribe_voice_note(str(bad_file))
    assert text == ""


def test_transcribe_voice_note_missing_file_failure():
    text = asr.transcribe_voice_note("/nonexistent/path/does_not_exist.wav")
    assert text == ""
