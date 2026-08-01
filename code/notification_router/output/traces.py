"""Inspectable, deterministic per-message decision traces."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path


@dataclass(frozen=True, slots=True)
class EvidenceTrace:
    """The validated historical support used by the action router."""

    source: str
    selected_ids: tuple[str, ...]
    selected_scores: tuple[float, ...]
    support: int
    agreement: float
    top_score: float


@dataclass(frozen=True, slots=True)
class DecisionTrace:
    """A compact explanation of one final routing decision."""

    message_id: str
    base_action: str
    final_action: str
    message_type: str
    rule: str
    safety_flags: tuple[str, ...]
    evidence: EvidenceTrace
    contextual_confidence: float
    final_confidence: float
    media_type: str = "text"
    media_status: str = "not_applicable"
    media_quality: float = 1.0
    media_conflict: bool = False

    def with_media(
        self,
        *,
        final_confidence: float,
        media_type: str,
        media_status: str,
        media_quality: float,
        media_conflict: bool,
    ) -> DecisionTrace:
        """Return a trace completed with the media calibration outcome."""
        return replace(
            self,
            final_confidence=round(final_confidence, 2),
            media_type=media_type,
            media_status=media_status,
            media_quality=round(media_quality, 4),
            media_conflict=media_conflict,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize with stable field names for JSONL audit artifacts."""
        return asdict(self)


def write_decision_traces(path: Path, traces: tuple[DecisionTrace, ...]) -> None:
    """Atomically write deterministic UTF-8/LF JSONL traces."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    payload = "".join(
        json.dumps(trace.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
        for trace in traces
    )
    temporary.write_text(payload, encoding="utf-8", newline="\n")
    temporary.replace(path)
