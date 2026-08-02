"""Optional/stretch: if Ollama is installed and running locally, use it only
to rephrase the `reason` text (never as the sole decision source). The
pipeline must produce identical action/message_type/confidence with or
without this module — it only touches `reason` wording, and only when it can
confirm Ollama is reachable. Any failure silently falls back to the rules
engine's reason text.
"""
from __future__ import annotations

import json
import os
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")


def _ollama_available() -> bool:
    try:
        req = urllib.request.Request(OLLAMA_URL.replace("/api/generate", "/api/tags"))
        with urllib.request.urlopen(req, timeout=0.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def rephrase_reason(action: str, message_type: str, base_reason: str, message_text: str) -> str:
    """Return a possibly-rephrased reason. Falls back to `base_reason` on any
    error, timeout, or when Ollama isn't running -- this is a pure cosmetic
    enhancement, never a decision input.
    """
    if not _ollama_available():
        return base_reason

    prompt = (
        "Rewrite this notification-routing justification in one short, plain "
        "sentence, keeping the same meaning and facts. Do not invent new facts.\n"
        f"Decision: {action} / {message_type}\n"
        f"Justification: {base_reason}\n"
        "Rewritten sentence:"
    )
    try:
        payload = json.dumps({"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}).encode("utf-8")
        req = urllib.request.Request(
            OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rewritten = (data.get("response") or "").strip()
        return rewritten if rewritten else base_reason
    except Exception:
        return base_reason
