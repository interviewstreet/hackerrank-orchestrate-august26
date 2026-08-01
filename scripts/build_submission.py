"""Build and verify the deterministic HackerRank code submission archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path, PurePosixPath

ROOT_FILES = (
    ".env.example",
    "AGENTS.md",
    "README.md",
    "problem_statement.md",
    "pyproject.toml",
    "requirements.txt",
)
SOURCE_ROOTS = ("code", "scripts", "tests")
EXCLUDED_PARTS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "artifacts",
    "cache",
}
EXCLUDED_SUFFIXES = {".log", ".pyc", ".pyo", ".zip"}
SECRET_ASSIGNMENT = re.compile(
    rb"(?m)^\s*(?:(?:[A-Z0-9]+_)*(?:API_KEY|ACCESS_TOKEN|AUTH_TOKEN|SECRET|"
    rb"PASSWORD|PRIVATE_KEY))"
    rb"\s*=\s*([^\s#]+)"
)
FIXED_TIMESTAMP = (2026, 8, 1, 0, 0, 0)
MANIFEST_NAME = "SUBMISSION_MANIFEST.json"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _is_allowed(path: Path, repo_root: Path) -> bool:
    relative = path.relative_to(repo_root)
    return bool(
        path.is_file()
        and not (set(relative.parts) & EXCLUDED_PARTS)
        and path.suffix.lower() not in EXCLUDED_SUFFIXES
        and path.name != ".env"
    )


def collect_files(repo_root: Path) -> tuple[Path, ...]:
    """Collect only explicit submission files in stable archive order."""
    paths: list[Path] = []
    for name in ROOT_FILES:
        path = repo_root / name
        if not path.is_file():
            raise FileNotFoundError(f"Required submission file is missing: {name}")
        paths.append(path)
    for root_name in SOURCE_ROOTS:
        root = repo_root / root_name
        if not root.is_dir():
            raise FileNotFoundError(f"Required submission directory is missing: {root_name}")
        paths.extend(path for path in root.rglob("*") if _is_allowed(path, repo_root))
    return tuple(sorted(set(paths), key=lambda path: path.relative_to(repo_root).as_posix()))


def _assert_no_secrets(relative: str, payload: bytes) -> None:
    match = SECRET_ASSIGNMENT.search(payload)
    if match and match.group(1).strip():
        raise ValueError(f"Possible populated secret assignment in {relative}")


def _zip_info(relative: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(relative, FIXED_TIMESTAMP)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def build_archive(repo_root: Path, output_path: Path) -> dict[str, object]:
    """Build an allowlisted, deterministic ZIP and return its verified report."""
    repo_root = repo_root.resolve()
    output_path = output_path.resolve()
    files = collect_files(repo_root)
    payloads: dict[str, bytes] = {}
    for path in files:
        relative = path.relative_to(repo_root).as_posix()
        payload = path.read_bytes()
        _assert_no_secrets(relative, payload)
        payloads[relative] = payload

    manifest = {
        "format": 1,
        "files": {relative: _sha256(payload) for relative, payload in payloads.items()},
    }
    manifest_payload = (
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    with zipfile.ZipFile(temporary, "w", strict_timestamps=True) as archive:
        for relative, payload in payloads.items():
            archive.writestr(_zip_info(relative), payload)
        archive.writestr(_zip_info(MANIFEST_NAME), manifest_payload)
    temporary.replace(output_path)
    return verify_archive(output_path)


def verify_archive(path: Path) -> dict[str, object]:
    """Verify structure, manifest hashes, duplicates, traversal, and secrets."""
    archive_bytes = path.read_bytes()
    with zipfile.ZipFile(path, "r") as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Submission archive contains duplicate paths")
        for name in names:
            pure = PurePosixPath(name)
            if pure.is_absolute() or ".." in pure.parts or "\\" in name:
                raise ValueError(f"Unsafe archive path: {name}")
            if set(pure.parts) & EXCLUDED_PARTS or pure.suffix.lower() in EXCLUDED_SUFFIXES:
                raise ValueError(f"Forbidden archive path: {name}")
        if MANIFEST_NAME not in names:
            raise ValueError("Submission archive is missing its manifest")
        manifest = json.loads(archive.read(MANIFEST_NAME))
        expected_files = manifest.get("files", {})
        actual_files = set(names) - {MANIFEST_NAME}
        if set(expected_files) != actual_files:
            raise ValueError("Submission manifest does not match archive contents")
        for name, expected_hash in expected_files.items():
            payload = archive.read(name)
            _assert_no_secrets(name, payload)
            if _sha256(payload) != expected_hash:
                raise ValueError(f"Submission hash mismatch: {name}")
    return {
        "path": str(path.resolve()),
        "files": len(names) - 1,
        "manifest": MANIFEST_NAME,
        "size_bytes": len(archive_bytes),
        "sha256": _sha256(archive_bytes),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="Archive path; defaults to code.zip in the repository root.",
    )
    parser.add_argument(
        "--verify",
        type=Path,
        metavar="PATH",
        help="Verify an existing archive instead of building one.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    report = (
        verify_archive(args.verify)
        if args.verify
        else build_archive(repo_root, args.output or repo_root / "code.zip")
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
