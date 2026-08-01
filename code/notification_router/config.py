"""Cross-platform configuration and executable discovery."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path


def _first_existing_path(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _discover_executable(env_name: str, command: str, candidates: list[Path]) -> Path | None:
    override = os.getenv(env_name, "").strip()
    if override:
        path = Path(override).expanduser()
        return path.resolve() if path.is_file() else None

    discovered = shutil.which(command)
    if discovered:
        return Path(discovered).resolve()
    return _first_existing_path(candidates)


@dataclass(frozen=True, slots=True)
class Settings:
    """Resolved settings shared by all router modules."""

    repo_root: Path
    dataset_dir: Path
    cache_dir: Path
    artifacts_dir: Path
    tesseract_cmd: Path | None
    ffmpeg_binary: Path | None
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    random_seed: int

    @classmethod
    def from_environment(cls) -> Settings:
        """Build settings using environment overrides and safe platform defaults."""
        repo_root = Path(__file__).resolve().parents[2]
        program_files = Path(os.getenv("ProgramFiles", "C:/Program Files"))
        local_app_data = Path(os.getenv("LOCALAPPDATA", ""))

        tesseract = _discover_executable(
            "TESSERACT_CMD",
            "tesseract",
            [program_files / "Tesseract-OCR" / "tesseract.exe"],
        )
        ffmpeg_candidates = []
        winget_packages = local_app_data / "Microsoft" / "WinGet" / "Packages"
        if winget_packages.is_dir():
            ffmpeg_candidates.extend(winget_packages.glob("Gyan.FFmpeg_*/*/bin/ffmpeg.exe"))
        ffmpeg = _discover_executable("FFMPEG_BINARY", "ffmpeg", ffmpeg_candidates)

        return cls(
            repo_root=repo_root,
            dataset_dir=repo_root / "dataset",
            cache_dir=repo_root / "code" / "cache",
            artifacts_dir=repo_root / "code" / "artifacts",
            tesseract_cmd=tesseract,
            ffmpeg_binary=ffmpeg,
            whisper_model=os.getenv("WHISPER_MODEL", "small"),
            whisper_device=os.getenv("WHISPER_DEVICE", "cpu"),
            whisper_compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
            random_seed=int(os.getenv("ROUTER_SEED", "202608")),
        )
