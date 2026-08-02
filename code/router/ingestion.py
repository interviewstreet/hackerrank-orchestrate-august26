"""Provider-neutral ingestion of the participant-facing dataset.

Loads only the participant-facing CSV tables named in `AGENTS.md` section
6.1 (`dataset/` contract) from a caller-provided dataset root, normalizes
null-like CSV values, and returns a typed, read-only ingestion result.

This module intentionally does no cross-file validation, ID-uniqueness
checking, media-path resolution, or output/classification behavior — see
`router/validation.py` for cross-file and referential checks that consume
the result of `ingest_dataset`.

`dataset/sample_messages.csv` is not loaded here: per `AGENTS.md`, it is a
solved example that is not an input to evaluation.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

# ---------------------------------------------------------------------------
# Participant-facing table schemas (dataset/ contract, AGENTS.md section 6.1)
# ---------------------------------------------------------------------------

# Each entry maps the logical table name to (csv filename, required header
# fields). Header fields reflect the actual header row of each
# participant-facing CSV as shipped in this repository's dataset/.
REQUIRED_TABLES: Mapping[str, tuple[str, tuple[str, ...]]] = {
    "messages": (
        "messages.csv",
        (
            "message_id",
            "user_id",
            "conversation_type",
            "group_id",
            "business_id",
            "sender_user_id",
            "created_at",
            "message_text",
            "media_type",
            "media_id",
            "forwarded_count",
        ),
    ),
    "users": (
        "users.csv",
        (
            "user_id",
            "do_not_disturb_window",
            "messages_opened_30d",
            "messages_replied_30d",
            "notifications_dismissed_30d",
            "messages_reported_30d",
        ),
    ),
    "groups": (
        "groups.csv",
        (
            "group_id",
            "group_name",
            "group_type",
            "member_count",
            "admin_count",
            "created_at",
            "messages_30d",
        ),
    ),
    "group_members": (
        "group_members.csv",
        (
            "group_id",
            "user_id",
            "role",
            "joined_at",
            "messages_sent_30d",
            "messages_read_30d",
            "replies_sent_30d",
            "notifications_dismissed_30d",
            "group_muted_by_user",
        ),
    ),
    "business_accounts": (
        "business_accounts.csv",
        (
            "business_id",
            "display_name",
            "brand_name",
            "category",
            "verified",
            "official_domain",
            "domain_used_by_sender",
            "account_age_days",
            "messages_sent_30d",
            "user_reports_30d",
            "domain_used_by_sender_age_days",
        ),
    ),
    "user_business_history": (
        "user_business_history.csv",
        (
            "user_id",
            "business_id",
            "why_user_knows_account",
            "last_activity_at",
            "allows_promotions",
            "promotions_opted_out_at",
            "activity_count_180d",
            "messages_opened_30d",
            "messages_dismissed_30d",
            "messages_replied_30d",
            "last_reply_at",
        ),
    ),
    "message_history": (
        "message_history.csv",
        (
            "message_id",
            "user_id",
            "conversation_type",
            "group_id",
            "business_id",
            "sender_user_id",
            "created_at",
            "message_text",
            "media_type",
            "media_id",
            "forwarded_count",
        ),
    ),
    "message_events": (
        "message_events.csv",
        (
            "user_id",
            "message_id",
            "message_opened",
            "message_replied",
            "reaction_time_minutes",
            "notification_dismissed",
            "muted_after_message",
            "message_reported",
        ),
    ),
    "images": (
        "images.csv",
        ("image_id", "file_path"),
    ),
    "voice_notes": (
        "voice_notes.csv",
        ("voice_note_id", "file_path"),
    ),
    "daily_notification_summary": (
        "daily_notification_summary.csv",
        (
            "user_id",
            "date",
            "notifications_sent",
            "notifications_dismissed",
        ),
    ),
}

# Common null-like spellings normalized to Python `None`. Deliberately does
# NOT include words such as "unknown" that are meaningful participant-facing
# values in this dataset (e.g. business_accounts.csv `brand_name`).
_NULL_SPELLINGS = frozenset({"na", "n/a", "null", "none", "nil", "-", "nan"})


class IngestionError(Exception):
    """Raised when the dataset root is missing a required participant-facing
    file, or a required file's header does not match its known schema.

    This is always a fatal, pre-evaluation error: ingestion cannot proceed
    without the required structural shape of the dataset contract.
    """


def normalize_null(value: str | None) -> str | None:
    """Normalize a raw CSV cell to `None` when it is empty, whitespace-only,
    or a common null spelling (case-insensitive). Otherwise returns the
    value with surrounding whitespace stripped, preserving internal
    whitespace/newlines and meaningful text content.
    """
    if value is None:
        return None
    stripped = value.strip()
    if stripped == "":
        return None
    if stripped.casefold() in _NULL_SPELLINGS:
        return None
    return stripped


@dataclass(frozen=True)
class IngestedTable:
    """One loaded, header-validated, null-normalized participant-facing CSV
    table."""

    name: str
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[Mapping[str, str | None], ...]


@dataclass(frozen=True)
class IngestedDataset:
    """The complete set of loaded participant-facing tables for one dataset
    root, keyed by logical table name (see `REQUIRED_TABLES`)."""

    root: Path
    tables: Mapping[str, IngestedTable]

    def __getitem__(self, table_name: str) -> IngestedTable:
        return self.tables[table_name]


def _load_table(root: Path, table_name: str, filename: str, required_header: tuple[str, ...]) -> IngestedTable:
    path = root / filename
    if not path.is_file():
        raise IngestionError(
            f"required participant-facing file is missing: {filename!r} "
            f"(expected at {path})"
        )

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        missing = [field for field in required_header if field not in fieldnames]
        if missing:
            raise IngestionError(
                f"{filename!r} is missing required header field(s) {missing}; "
                f"found header {list(fieldnames)!r}"
            )
        rows = tuple(
            {key: normalize_null(value) for key, value in row.items()}
            for row in reader
        )

    return IngestedTable(name=table_name, path=path, fieldnames=fieldnames, rows=rows)


def ingest_dataset(dataset_root: str | Path) -> IngestedDataset:
    """Load every required participant-facing table from `dataset_root`.

    Raises `IngestionError` if any required file is missing or its header
    does not contain the required participant-facing fields. Does not
    perform cross-file validation, ID-uniqueness checks, or media
    resolution — see `router.validation.validate_dataset`.
    """
    root = Path(dataset_root)
    tables = {
        table_name: _load_table(root, table_name, filename, required_header)
        for table_name, (filename, required_header) in REQUIRED_TABLES.items()
    }
    return IngestedDataset(root=root, tables=tables)
