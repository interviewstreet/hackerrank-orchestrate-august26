"""Deterministic content-hash cache for expensive media extraction."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class CacheLookup:
    """One resolved cache key and its optional JSON payload."""

    key: str
    payload: dict[str, Any] | None

    @property
    def hit(self) -> bool:
        return self.payload is not None


class MediaCache:
    """Store extractor results by media bytes plus extractor configuration."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @staticmethod
    def _digest(path: Path, namespace: str) -> str:
        digest = hashlib.sha256()
        digest.update(namespace.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def lookup(self, path: Path, namespace: str) -> CacheLookup:
        """Return a validated cached JSON object when one exists."""
        key = self._digest(path, namespace)
        cache_path = self.root / namespace / f"{key}.json"
        if not cache_path.is_file():
            return CacheLookup(key=key, payload=None)
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return CacheLookup(key=key, payload=None)
        if not isinstance(payload, dict) or payload.get("cache_key") != key:
            return CacheLookup(key=key, payload=None)
        return CacheLookup(key=key, payload=payload)

    def store(self, namespace: str, key: str, payload: dict[str, Any]) -> Path:
        """Atomically write one JSON payload without exposing partial results."""
        cache_dir = self.root / namespace
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{key}.json"
        serialized = json.dumps(
            {**payload, "cache_key": key},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{key}.", suffix=".tmp", dir=cache_dir
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(serialized)
                handle.write("\n")
            os.replace(temporary_path, cache_path)
        finally:
            temporary_path.unlink(missing_ok=True)
        return cache_path
