"""Final submission output validation, atomic CSV writing, and the optional
broker-neutral JSONL routing handoff.

This module is the last stage of the pipeline: it validates a *complete*
set of already-produced `router.models.SubmissionRecord` values against the
expected incoming message id set and the known historical evidence id set,
then -- and only then -- atomically writes the mandated `output.csv`.

It never decides a routing action or message type (see `router.policy`),
never reads `dataset/` itself (all id sets are supplied by the caller as
generic iterables), and never adds CLI/overwrite-policy behavior (see the
deferred CLI task). No queue/broker/network client is used anywhere here;
the optional JSONL routing handoff is a broker-neutral file artifact only,
never a replacement for `output.csv`.

Public API:

- `OutputValidationError`: raised for any submission-record-set validation
  failure.
- `validate_submission_records(records, incoming_ids, history_ids)`:
  validate a record set without writing anything.
- `CSV_FIELDNAMES`: the immutable, exact `output.csv` header/order.
- `write_submission_csv(records, incoming_ids, history_ids, output_path)`:
  validate, then atomically write `output_path`.
- `HandoffValidationError`: raised for any handoff-record validation
  failure.
- `HandoffRecord`: one validated, typed internal routing handoff row.
- `HANDOFF_SCHEMA_VERSION`: the only accepted `schema_version` value.
- `write_handoff_jsonl(handoff_records, handoff_path)`: atomically write one
  JSON object per line, deterministically encoded.

Deterministic and stdlib-only: no wall-clock time, randomness, network,
ML/LLM, queue/broker client, or third-party provider SDK is used anywhere
in this module.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, fields
from pathlib import Path

from router.models import (
    ALLOWED_ACTIONS,
    ALLOWED_MESSAGE_TYPES,
    SubmissionRecord,
)

# ---------------------------------------------------------------------------
# Submission CSV contract
# ---------------------------------------------------------------------------

# Immutable, exact header/order for the mandated submission file. Never
# reorder or rename these fields; downstream evaluation depends on this
# exact sequence (see AGENTS.md section 6.2).
CSV_FIELDNAMES: tuple[str, ...] = (
    "message_id",
    "action",
    "message_type",
    "reason",
    "confidence",
    "evidence_message_ids",
)

_NO_EVIDENCE = "none"
_INCOMING_MESSAGE_ID_RE = re.compile(r"^msg_\d{3}$")
_HISTORICAL_MESSAGE_ID_RE = re.compile(r"^message_\d{4}$")


class OutputValidationError(ValueError):
    """Raised when a submission record set fails final validation: a
    non-`SubmissionRecord` entry, an invalid/out-of-range/non-finite
    confidence, an invalid action/message_type, a
    missing/duplicate/extra incoming id, an evidence id that does not
    resolve against the supplied historical id set (or that is itself a
    raw incoming id), or a non-meaningful reason. Every field is
    independently re-validated here -- this module never relies solely
    on `SubmissionRecord.__post_init__`, so a bypass-constructed
    instance (one that skips its own dataclass validation) is still
    rejected before any write occurs. Never raised for filesystem
    conditions -- this module never consults the dataset filesystem
    itself."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise OutputValidationError(message)


def _validate_action(action: str, message_id: str) -> None:
    _require(
        isinstance(action, str) and action in ALLOWED_ACTIONS,
        f"record {message_id!r} has an invalid action: {action!r} "
        f"(must be one of {sorted(ALLOWED_ACTIONS)})",
    )


def _validate_message_type(message_type: str, message_id: str) -> None:
    _require(
        isinstance(message_type, str) and message_type in ALLOWED_MESSAGE_TYPES,
        f"record {message_id!r} has an invalid message_type: {message_type!r} "
        f"(must be one of {sorted(ALLOWED_MESSAGE_TYPES)})",
    )


def _validate_confidence(confidence: float, message_id: str) -> None:
    _require(
        isinstance(confidence, (int, float)) and not isinstance(confidence, bool),
        f"record {message_id!r} has a non-numeric confidence: {confidence!r} "
        "(must be an int or float, not bool)",
    )
    _require(
        math.isfinite(confidence),
        f"record {message_id!r} has a non-finite confidence: {confidence!r} "
        "(NaN and +/-infinity are rejected)",
    )
    _require(
        0 <= confidence <= 1,
        f"record {message_id!r} has an out-of-range confidence: {confidence!r} "
        "(must be within the inclusive range [0, 1])",
    )


def _validate_reason(reason: str, message_id: str) -> None:
    _require(
        isinstance(reason, str) and reason.strip() != "",
        f"record {message_id!r} has a non-meaningful reason: {reason!r} "
        "(reason must be a non-empty, non-whitespace-only string)",
    )


def _validate_evidence_against_history(
    evidence_message_ids: str,
    history_ids: frozenset[str],
    incoming_ids: frozenset[str],
    message_id: str,
) -> None:
    """`SubmissionRecord.__post_init__` already enforces the
    'none'-or-semicolon-separated-message_#### shape; this re-validates
    each id against the caller-supplied known history id set (never the
    filesystem) and defensively re-confirms no raw incoming id slipped
    through as evidence."""
    if evidence_message_ids == _NO_EVIDENCE:
        return
    for evidence_id in evidence_message_ids.split(";"):
        _require(
            evidence_id not in incoming_ids and not _INCOMING_MESSAGE_ID_RE.match(evidence_id),
            f"record {message_id!r} names a raw incoming message id "
            f"{evidence_id!r} as evidence; evidence must reference only "
            "historical 'message_####' ids, never incoming 'msg_###' ids",
        )
        _require(
            bool(_HISTORICAL_MESSAGE_ID_RE.match(evidence_id)),
            f"record {message_id!r} evidence id {evidence_id!r} does not "
            "match the historical 'message_####' namespace",
        )
        _require(
            evidence_id in history_ids,
            f"record {message_id!r} evidence id {evidence_id!r} is not a "
            "known historical message id",
        )


def validate_submission_records(
    records: Iterable[SubmissionRecord],
    incoming_ids: Iterable[str],
    history_ids: Iterable[str],
) -> tuple[SubmissionRecord, ...]:
    """Validate a submission record set as a whole before it may ever be
    written.

    `incoming_ids` and `history_ids` are generic iterables (lists, sets,
    tuples, generators) of the expected incoming `msg_###` ids and the
    known historical `message_####` evidence ids respectively. This
    function never reads `dataset/` itself -- callers assemble these id
    sets from whatever ingestion/context stage they trust.

    Enforces:
    - `records` materializes to a tuple (so a one-shot iterable/generator
      can still be validated and reused by a writer);
    - every record is a `SubmissionRecord` instance;
    - every record's `action`, `message_type`, and `confidence` are
      independently re-validated here (this module never relies solely
      on `SubmissionRecord.__post_init__`, so a bypass-constructed
      instance -- one that skips its own dataclass validation -- is
      still rejected before any write occurs): `action` must be a
      string in `router.models.ALLOWED_ACTIONS`, `message_type` must be
      a string in `router.models.ALLOWED_MESSAGE_TYPES`, and
      `confidence` must be a non-bool `int`/`float`, finite (never NaN
      or +/-infinity), and within the inclusive range [0, 1];
    - exactly one record exists for each id in `incoming_ids`: no
      duplicates, no missing ids, no extra/unexpected ids;
    - `reason` is non-empty and not whitespace-only;
    - `evidence_message_ids` is `none` or every listed id is a known
      historical id (per `history_ids`) and never a raw incoming id.

    Raises `OutputValidationError` on the first class of failure found;
    never raises for filesystem/IO reasons.
    """
    materialized_records = tuple(records)
    incoming_id_set = frozenset(incoming_ids)
    history_id_set = frozenset(history_ids)

    for record in materialized_records:
        _require(
            isinstance(record, SubmissionRecord),
            f"every record must be a router.models.SubmissionRecord, got {type(record).__name__}",
        )

    seen_ids = [record.message_id for record in materialized_records]
    id_counts = Counter(seen_ids)

    duplicates = sorted(mid for mid, count in id_counts.items() if count > 1)
    _require(
        not duplicates,
        f"duplicate message_id(s) in submission record set: {duplicates}",
    )

    present_ids = frozenset(seen_ids)
    missing_ids = sorted(incoming_id_set - present_ids)
    _require(
        not missing_ids,
        f"missing submission record(s) for incoming message_id(s): {missing_ids}",
    )

    extra_ids = sorted(present_ids - incoming_id_set)
    _require(
        not extra_ids,
        f"unexpected submission record(s) for unknown message_id(s): {extra_ids}",
    )

    for record in materialized_records:
        _validate_action(record.action, record.message_id)
        _validate_message_type(record.message_type, record.message_id)
        _validate_confidence(record.confidence, record.message_id)
        _validate_reason(record.reason, record.message_id)
        _validate_evidence_against_history(
            record.evidence_message_ids, history_id_set, incoming_id_set, record.message_id
        )

    return materialized_records


def _format_row(record: SubmissionRecord) -> dict[str, str]:
    return {
        "message_id": record.message_id,
        "action": record.action,
        "message_type": record.message_type,
        "reason": record.reason,
        "confidence": repr(record.confidence) if isinstance(record.confidence, float) else str(record.confidence),
        "evidence_message_ids": record.evidence_message_ids,
    }


def _atomic_write_text(target_path: Path, text: str) -> None:
    """Write `text` to `target_path` atomically: a temp file beside the
    target is written, flushed, fsync'd, then swapped into place with
    `os.replace`. On any failure before the replace, the temp file is
    removed and the existing target (if any) is left completely
    unchanged -- no partial target ever becomes observable."""
    target_path = Path(target_path)
    target_dir = target_path.parent
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.", suffix=".tmp", dir=str(target_dir)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def write_submission_csv(
    records: Iterable[SubmissionRecord],
    incoming_ids: Iterable[str],
    history_ids: Iterable[str],
    output_path: str | Path,
) -> None:
    """Validate `records` as a complete submission set, then atomically
    write the mandated `output.csv` contract to `output_path`.

    If validation fails, `OutputValidationError` propagates and neither a
    new target nor any temp file is created; an existing target at
    `output_path` is left byte-for-byte unchanged. If validation succeeds,
    the target is replaced atomically (temp file + flush + fsync +
    `os.replace`), so a concurrent reader never observes a partially
    written file.
    """
    validated_records = validate_submission_records(records, incoming_ids, history_ids)

    from io import StringIO

    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(CSV_FIELDNAMES))
    writer.writeheader()
    for record in validated_records:
        writer.writerow(_format_row(record))

    _atomic_write_text(Path(output_path), buffer.getvalue())


# ---------------------------------------------------------------------------
# Internal routing handoff v1 (optional, broker-neutral)
# ---------------------------------------------------------------------------

HANDOFF_SCHEMA_VERSION = "routing-handoff-v1"

# Bounded, documented risk/trust level vocabulary. Deliberately coarse
# labels only -- never raw scores or free text -- so the handoff stays a
# safe, bounded classification summary.
ALLOWED_RISK_LEVELS: frozenset[str] = frozenset({"low", "medium", "high"})
ALLOWED_TRUST_LEVELS: frozenset[str] = frozenset({"low", "medium", "high"})

# Bounded, documented top-level-domain vocabulary for the handoff. This is
# intentionally the same coarse conversation-domain vocabulary already used
# internally by classification (`personal`/`group`/`business`/`unknown`),
# never a raw free-text field.
ALLOWED_TOP_LEVEL_DOMAINS: frozenset[str] = frozenset(
    {"personal", "group", "business", "unknown"}
)

# Bounded, documented classification topic-tag vocabulary. Mirrors
# `router.classification.ALLOWED_TOPICS` by value (this module does not
# import classification.py to avoid a dependency this task does not need)
# so `topic_tags` can only ever be a finite set of classification labels,
# never a copy of raw message content.
ALLOWED_TOPIC_TAGS: frozenset[str] = frozenset(
    {
        "scam_pattern",
        "urgent",
        "payment",
        "promotion",
        "business_update",
        "forward",
        "event",
        "sports_social",
        "greeting",
        "general",
    }
)

# Bounded, documented set of safe policy-basis rule identifiers. This is
# deliberately a fixed, short, auditable vocabulary of *rule names* -- never
# an arbitrary/raw rationale string copied from `InternalAssessment.rationale`.
ALLOWED_POLICY_BASIS: frozenset[str] = frozenset(
    {
        "scam_spam_action",
        "urgent_action",
        "muted_group_action",
        "dnd_action",
        "promotion_opted_in_action",
        "promotion_opted_out_action",
        "trusted_business_action",
        "baseline_action",
        "user_override",
    }
)

# A correlation id is a short, opaque, safe token used only to correlate a
# handoff record with its originating request/run -- never raw user
# content. Bounded length, restricted character set.
_CORRELATION_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")

# Maximum number of topic tags a single handoff record may carry. Keeps the
# collection small/finite, consistent with the bounded evidence-id limit
# used elsewhere in this codebase (`router.context._MAX_EVIDENCE`).
_MAX_TOPIC_TAGS = 8

# Maximum length for a policy_basis value. Redundant with the fixed
# vocabulary check above, but documents the "bounded" requirement
# explicitly and defends against a future accidental vocabulary expansion
# that forgets the bound.
_MAX_POLICY_BASIS_LENGTH = 64


class HandoffValidationError(ValueError):
    """Raised when a `HandoffRecord` is constructed with invalid,
    unsafe, or unbounded data: an invalid enum/confidence/message id, an
    unrecognized schema version, a topic tag or policy_basis value outside
    the bounded safe vocabulary, or an unsafe/oversized correlation id."""


def _handoff_require(condition: bool, message: str) -> None:
    if not condition:
        raise HandoffValidationError(message)


@dataclass(frozen=True)
class HandoffRecord:
    """One validated, typed internal routing handoff row (schema v1).

    This is a dedicated handoff contract defined here -- it intentionally
    does not modify or extend `router.models.SubmissionRecord` or
    `router.models.InternalAssessment`. It is optional and broker-neutral:
    no queue/network/client is used anywhere in this module, and producing
    or writing a handoff record never replaces the mandated `output.csv`.

    Every field is a safe, bounded, already-classified value. No raw
    message text, raw media content, media IDs, credentials, or avoidable
    PII is representable here:
    - `topic_tags` is restricted to `ALLOWED_TOPIC_TAGS`, a finite
      classification-label vocabulary, never free message content.
    - `policy_basis` is restricted to `ALLOWED_POLICY_BASIS`, a finite set
      of safe rule identifiers, never a copied raw rationale string.
    - `risk_level`/`trust_level` are coarse bucketed labels, never raw
      scores or free text.
    - `correlation_id` is a short, opaque, restricted-character token.
    """

    schema_version: str
    message_id: str
    top_level_domain: str
    topic_tags: tuple[str, ...]
    action: str
    message_type: str
    confidence: float
    risk_level: str
    trust_level: str
    policy_basis: str
    correlation_id: str

    def __post_init__(self) -> None:
        _handoff_require(
            self.schema_version == HANDOFF_SCHEMA_VERSION,
            f"schema_version must be {HANDOFF_SCHEMA_VERSION!r}, got {self.schema_version!r}",
        )
        _handoff_require(
            isinstance(self.message_id, str) and bool(_INCOMING_MESSAGE_ID_RE.match(self.message_id)),
            f"message_id must match the incoming 'msg_###' namespace, got {self.message_id!r}",
        )
        _handoff_require(
            self.top_level_domain in ALLOWED_TOP_LEVEL_DOMAINS,
            f"top_level_domain must be one of {sorted(ALLOWED_TOP_LEVEL_DOMAINS)}, "
            f"got {self.top_level_domain!r}",
        )
        _handoff_require(
            isinstance(self.topic_tags, tuple),
            f"topic_tags must be a tuple of safe classification labels, got {type(self.topic_tags).__name__}",
        )
        _handoff_require(
            0 < len(self.topic_tags) <= _MAX_TOPIC_TAGS,
            f"topic_tags must contain between 1 and {_MAX_TOPIC_TAGS} labels, got {len(self.topic_tags)}",
        )
        for tag in self.topic_tags:
            _handoff_require(
                tag in ALLOWED_TOPIC_TAGS,
                f"topic_tags entry {tag!r} is not a recognized classification label; "
                f"expected one of {sorted(ALLOWED_TOPIC_TAGS)}",
            )
        _handoff_require(
            self.action in ALLOWED_ACTIONS,
            f"action must be one of {sorted(ALLOWED_ACTIONS)}, got {self.action!r}",
        )
        _handoff_require(
            self.message_type in ALLOWED_MESSAGE_TYPES,
            f"message_type must be one of {sorted(ALLOWED_MESSAGE_TYPES)}, got {self.message_type!r}",
        )
        _handoff_require(
            isinstance(self.confidence, (int, float)) and not isinstance(self.confidence, bool),
            f"confidence must be numeric, got {self.confidence!r}",
        )
        _handoff_require(
            0 <= self.confidence <= 1,
            f"confidence must be within the inclusive range [0, 1], got {self.confidence!r}",
        )
        _handoff_require(
            self.risk_level in ALLOWED_RISK_LEVELS,
            f"risk_level must be one of {sorted(ALLOWED_RISK_LEVELS)}, got {self.risk_level!r}",
        )
        _handoff_require(
            self.trust_level in ALLOWED_TRUST_LEVELS,
            f"trust_level must be one of {sorted(ALLOWED_TRUST_LEVELS)}, got {self.trust_level!r}",
        )
        _handoff_require(
            isinstance(self.policy_basis, str) and len(self.policy_basis) <= _MAX_POLICY_BASIS_LENGTH,
            "policy_basis must be a bounded safe rule identifier "
            f"(<= {_MAX_POLICY_BASIS_LENGTH} chars), got {self.policy_basis!r}",
        )
        _handoff_require(
            self.policy_basis in ALLOWED_POLICY_BASIS,
            f"policy_basis must be one of {sorted(ALLOWED_POLICY_BASIS)}, got {self.policy_basis!r}",
        )
        _handoff_require(
            isinstance(self.correlation_id, str) and bool(_CORRELATION_ID_RE.match(self.correlation_id)),
            "correlation_id must be a short, opaque token matching "
            f"{_CORRELATION_ID_RE.pattern!r}, got {self.correlation_id!r}",
        )

    def to_json_dict(self) -> dict[str, object]:
        """Serialize to a plain, deterministically ordered dict matching
        the documented handoff v1 field order. `topic_tags` is rendered as
        a JSON array (from the internal tuple) for interoperable JSONL
        consumption."""
        return {
            "schema_version": self.schema_version,
            "message_id": self.message_id,
            "top_level_domain": self.top_level_domain,
            "topic_tags": list(self.topic_tags),
            "action": self.action,
            "message_type": self.message_type,
            "confidence": self.confidence,
            "risk_level": self.risk_level,
            "trust_level": self.trust_level,
            "policy_basis": self.policy_basis,
            "correlation_id": self.correlation_id,
        }


def write_handoff_jsonl(
    handoff_records: Iterable[HandoffRecord],
    handoff_path: str | Path,
) -> None:
    """Atomically write `handoff_records` as one JSON object per line to
    `handoff_path`.

    Each record must already be a validated `HandoffRecord` (validation
    happens at `HandoffRecord` construction time, not here). Serialization
    is deterministic: keys are written in the fixed, documented field
    order via `HandoffRecord.to_json_dict`, `json.dumps` is called with
    `sort_keys=False` (to preserve that documented order) and a fixed
    separator/ensure_ascii configuration, so encoding the same input
    always produces byte-identical output.

    This is optional, broker-neutral, and never a replacement for
    `output.csv`: no queue/network/client is used here. The write itself
    is atomic (temp file + flush + fsync + `os.replace`), matching
    `write_submission_csv`'s atomicity guarantee.
    """
    lines = []
    for record in handoff_records:
        _handoff_require(
            isinstance(record, HandoffRecord),
            f"every handoff record must be a router.output.HandoffRecord, got {type(record).__name__}",
        )
        lines.append(
            json.dumps(
                record.to_json_dict(),
                ensure_ascii=True,
                sort_keys=False,
                separators=(",", ":"),
            )
        )

    text = "".join(line + "\n" for line in lines)
    _atomic_write_text(Path(handoff_path), text)
