from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from notification_router.openai_media import transcribe_audio_openai


@dataclass(frozen=True)
class TranscriptionResult:
    text: str = ""
    confidence: float = 0.0
    provenance: str = "none"
    status: str = "missing"
    language: str = ""


_TRANSCRIPT_BY_HASH: dict[str, TranscriptionResult] = {}


def transcribe_audio_result(
    path_value: str,
    content_hash: str,
) -> TranscriptionResult:
    if content_hash and content_hash in _TRANSCRIPT_BY_HASH:
        return _TRANSCRIPT_BY_HASH[content_hash]
    path = Path(path_value)
    sidecar = path.with_suffix(".txt")
    if sidecar.is_file():
        transcript = " ".join(
            sidecar.read_text(encoding="utf-8").split()
        )[:4000]
        result = TranscriptionResult(
            text=transcript,
            confidence=0.9,
            provenance="sidecar",
            status="complete",
        )
        if content_hash:
            _TRANSCRIPT_BY_HASH[content_hash] = result
        return result

    if os.getenv("ENABLE_WHISPER") == "1":
        executable = shutil.which("whisper")
        if executable:
            local_result = _transcribe_local(path, executable)
            if local_result.text:
                if content_hash:
                    _TRANSCRIPT_BY_HASH[content_hash] = local_result
                return local_result

    external = transcribe_audio_openai(path_value, content_hash)
    if external.text:
        result = TranscriptionResult(
            text=external.text,
            confidence=external.confidence,
            provenance=external.provenance,
            status=external.status,
            language=external.language,
        )
        if content_hash:
            _TRANSCRIPT_BY_HASH[content_hash] = result
        return result
    return TranscriptionResult(
        provenance=external.provenance,
        status=external.status
        if external.status == "failed"
        else "missing",
    )


def _transcribe_local(
    path: Path,
    executable: str,
) -> TranscriptionResult:
    model = os.getenv("WHISPER_MODEL", "tiny")
    try:
        with tempfile.TemporaryDirectory() as output_dir:
            result = subprocess.run(
                [
                    executable,
                    str(path),
                    "--model",
                    model,
                    "--output_format",
                    "txt",
                    "--output_dir",
                    output_dir,
                    "--fp16",
                    "False",
                ],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            transcript_path = Path(output_dir) / f"{path.stem}.txt"
            if result.returncode != 0 or not transcript_path.is_file():
                return TranscriptionResult(
                    provenance=f"local_whisper:{model}",
                    status="failed",
                )
            transcript = " ".join(
                transcript_path.read_text(encoding="utf-8").split()
            )[:4000]
            return TranscriptionResult(
                text=transcript,
                confidence=0.7 if transcript else 0.0,
                provenance=f"local_whisper:{model}",
                status="complete" if transcript else "failed",
            )
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return TranscriptionResult(
            provenance=f"local_whisper:{model}",
            status="failed",
        )


def transcribe_audio(path_value: str, content_hash: str) -> str:
    return transcribe_audio_result(path_value, content_hash).text
