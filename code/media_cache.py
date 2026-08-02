"""Small persistent cache for expensive image and audio normalization calls.

The cache is intentionally provider-agnostic: entries are keyed by the media file's
content hash, while the stored payload records which provider/model produced it.
That lets a later run reuse already-normalized media without making another API call.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

CACHE_VERSION = 1


def media_cache_key(media_type: str, media_id: str, media_path: Path) -> str:
    """Return a stable key that changes whenever the underlying media bytes change."""

    digest = hashlib.sha256(media_path.read_bytes()).hexdigest()
    return f"{media_type}:{media_id}:{digest}"


class JsonMediaCache:
    """Read and atomically update a JSON cache stored outside the submission output."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self._entries: dict[str, dict[str, Any]] = {}
        self._dirty = False
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # A broken development cache should not prevent the router from running.
            return
        if payload.get("version") != CACHE_VERSION:
            return
        entries = payload.get("entries")
        if isinstance(entries, dict):
            self._entries = {
                str(key): value
                for key, value in entries.items()
                if isinstance(value, dict)
            }

    def get(self, key: str) -> dict[str, Any] | None:
        value = self._entries.get(key)
        return dict(value) if value is not None else None

    def set(self, key: str, value: dict[str, Any]) -> None:
        self._entries[key] = dict(value)
        self._dirty = True

    def flush(self) -> None:
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = {"version": CACHE_VERSION, "entries": self._entries}
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(self.path)
        self._dirty = False
