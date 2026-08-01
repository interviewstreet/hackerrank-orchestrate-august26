"""Deterministic submission packaging tests."""

from __future__ import annotations

import zipfile
from pathlib import Path

from scripts.build_submission import build_archive, verify_archive


def test_submission_archive_is_deterministic_and_allowlisted(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"
    first_report = build_archive(repo_root, first)
    second_report = build_archive(repo_root, second)

    assert first.read_bytes() == second.read_bytes()
    assert first_report["sha256"] == second_report["sha256"]
    with zipfile.ZipFile(first) as archive:
        names = archive.namelist()
    assert "code/main.py" in names
    assert "code/README.md" in names
    assert "requirements.txt" in names
    assert "tests/test_packaging.py" in names
    assert "SUBMISSION_MANIFEST.json" in names
    assert not any(name.startswith("dataset/") for name in names)
    assert not any("cache" in Path(name).parts for name in names)
    assert not any(name.endswith((".pyc", ".zip", ".log")) for name in names)


def test_built_submission_verifies(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    archive = tmp_path / "code.zip"
    build_archive(repo_root, archive)
    report = verify_archive(archive)
    assert report["files"] >= 40
    assert len(str(report["sha256"])) == 64
