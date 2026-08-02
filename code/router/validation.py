"""Cross-file validation of an already-ingested participant-facing dataset.

Consumes `router.ingestion.IngestedDataset` and produces a
`ValidationReport`: a clear distinction between fatal errors (which must
block evaluation) and non-fatal warnings (actionable diagnostics that do
not block evaluation).

No classification, policy, or output-writing logic lives here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from router.ingestion import IngestedDataset

_INCOMING_MESSAGE_ID_RE = re.compile(r"^msg_\d{3}$")


@dataclass(frozen=True)
class Finding:
    """One validation finding: which check produced it, the affected
    identifier (if any), and a human-readable message. Never includes full
    message text or other bulk corpus content."""

    check: str
    identifier: str | None
    detail: str


@dataclass(frozen=True)
class ValidationReport:
    """The outcome of validating one ingested dataset: fatal errors that
    must block evaluation, and non-fatal warnings that should be surfaced
    but do not block evaluation."""

    errors: tuple[Finding, ...] = field(default_factory=tuple)
    warnings: tuple[Finding, ...] = field(default_factory=tuple)

    @property
    def is_fatal(self) -> bool:
        return len(self.errors) > 0


def _check_unique_incoming_message_ids(dataset: IngestedDataset) -> list[Finding]:
    errors: list[Finding] = []
    seen: set[str] = set()
    for row in dataset["messages"].rows:
        message_id = row.get("message_id")
        if message_id is None:
            continue
        if message_id in seen:
            errors.append(
                Finding(
                    check="unique_incoming_message_id",
                    identifier=message_id,
                    detail=f"duplicate incoming message_id {message_id!r}",
                )
            )
        seen.add(message_id)
    return errors


def _check_incoming_message_id_format(dataset: IngestedDataset) -> list[Finding]:
    errors: list[Finding] = []
    for row in dataset["messages"].rows:
        message_id = row.get("message_id")
        if message_id is None or not _INCOMING_MESSAGE_ID_RE.match(message_id):
            errors.append(
                Finding(
                    check="incoming_message_id_format",
                    identifier=message_id,
                    detail=(
                        "message_id must match the incoming 'msg_###' "
                        f"namespace (exactly three digits), got {message_id!r}"
                    ),
                )
            )
    return errors


def _check_message_user_reference(dataset: IngestedDataset) -> list[Finding]:
    known_user_ids = {row.get("user_id") for row in dataset["users"].rows}
    errors: list[Finding] = []
    for row in dataset["messages"].rows:
        user_id = row.get("user_id")
        if user_id is not None and user_id not in known_user_ids:
            errors.append(
                Finding(
                    check="message_user_reference",
                    identifier=row.get("message_id"),
                    detail=f"messages.csv references unknown user_id {user_id!r}",
                )
            )
    return errors


def _check_message_group_reference(dataset: IngestedDataset) -> list[Finding]:
    known_group_ids = {row.get("group_id") for row in dataset["groups"].rows}
    warnings: list[Finding] = []
    for row in dataset["messages"].rows:
        group_id = row.get("group_id")
        if group_id is not None and group_id not in known_group_ids:
            warnings.append(
                Finding(
                    check="message_group_reference",
                    identifier=row.get("message_id"),
                    detail=f"messages.csv references unknown group_id {group_id!r}",
                )
            )
    return warnings


def _check_message_sender_reference(dataset: IngestedDataset) -> list[Finding]:
    known_user_ids = {row.get("user_id") for row in dataset["users"].rows}
    errors: list[Finding] = []
    for row in dataset["messages"].rows:
        sender_user_id = row.get("sender_user_id")
        if sender_user_id is not None and sender_user_id not in known_user_ids:
            errors.append(
                Finding(
                    check="message_sender_reference",
                    identifier=row.get("message_id"),
                    detail=(
                        f"messages.csv references unknown sender_user_id "
                        f"{sender_user_id!r}"
                    ),
                )
            )
    return errors


def _check_message_business_reference(dataset: IngestedDataset) -> list[Finding]:
    known_business_ids = {row.get("business_id") for row in dataset["business_accounts"].rows}
    errors: list[Finding] = []
    for row in dataset["messages"].rows:
        business_id = row.get("business_id")
        if business_id is not None and business_id not in known_business_ids:
            errors.append(
                Finding(
                    check="message_business_reference",
                    identifier=row.get("message_id"),
                    detail=(
                        f"messages.csv references unknown business_id {business_id!r}"
                    ),
                )
            )
    return errors


def _resolve_media_file_path(dataset_root: Path, file_path: str) -> Path | None:
    """Resolve a media table's file_path against the dataset root, returning
    the resolved absolute path, or None if the path escapes the dataset
    root (via `..` traversal or a symlink pointing outside the root)."""
    root = dataset_root.resolve()
    candidate = (dataset_root / file_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate


def _check_media_references(dataset: IngestedDataset) -> list[Finding]:
    """Validate that every media_id referenced from images.csv/voice_notes.csv
    resolves to a file that exists under the dataset root, and that no media
    file_path escapes the dataset root."""
    errors: list[Finding] = []

    # First, validate every row of images.csv/voice_notes.csv directly so
    # a rejected/escaping/missing path is reported even if no message in
    # this corpus happens to reference it.
    for media_type, (table_name, id_field) in _MEDIA_CATALOGS.items():
        for row in dataset[table_name].rows:
            file_path = row.get("file_path")
            media_id = row.get(id_field)
            if file_path is None:
                # A blank/null file_path is itself fatal: this catalog row
                # can never resolve to a local file, even if unreferenced
                # by any message in this corpus (defense in depth alongside
                # `_check_message_media_resolution`'s per-message check).
                errors.append(
                    Finding(
                        check="media_reference_resolves",
                        identifier=media_id,
                        detail=(
                            f"{table_name}.csv file_path for {media_id!r} "
                            "is blank/null and cannot resolve to a local "
                            "file"
                        ),
                    )
                )
                continue
            resolved = _resolve_media_file_path(dataset.root, file_path)
            if resolved is None:
                errors.append(
                    Finding(
                        check="media_path_escapes_root",
                        identifier=media_id,
                        detail=(
                            f"{table_name}.csv file_path for {media_id!r} "
                            f"escapes the dataset root: {file_path!r}"
                        ),
                    )
                )
            elif not resolved.is_file():
                errors.append(
                    Finding(
                        check="media_reference_resolves",
                        identifier=media_id,
                        detail=(
                            f"{table_name}.csv file_path for {media_id!r} "
                            f"does not exist on disk: {file_path!r}"
                        ),
                    )
                )

    return errors


def _check_media_catalog_id_integrity(dataset: IngestedDataset) -> list[Finding]:
    """Validate that every images.csv/voice_notes.csv catalog has
    deterministic, unambiguous IDs, independently within each catalog
    table.

    A blank/null catalog ID is fatal: such a row can never be looked up by
    any message. A duplicate catalog ID is fatal: without this check, a
    naive dict-comprehension-style id -> row lookup would silently collapse
    duplicate rows to whichever happens to be read last, masking an
    ambiguous or broken entry behind row order. This check runs
    independently of, and in addition to, `_check_message_media_resolution`
    (which builds its lookup by explicitly excluding ambiguous ids so
    message resolution itself can never depend on row order either).
    """
    errors: list[Finding] = []
    for media_type, (table_name, id_field) in _MEDIA_CATALOGS.items():
        seen: set[str] = set()
        for row in dataset[table_name].rows:
            media_id = row.get(id_field)
            if media_id is None:
                errors.append(
                    Finding(
                        check="media_catalog_id_blank",
                        identifier=None,
                        detail=(
                            f"{table_name}.csv has a row with a blank/null "
                            f"{id_field}; every catalog row must have a "
                            "non-blank id"
                        ),
                    )
                )
                continue
            if media_id in seen:
                errors.append(
                    Finding(
                        check="media_catalog_id_duplicate",
                        identifier=media_id,
                        detail=(
                            f"{table_name}.csv has more than one row with "
                            f"{id_field}={media_id!r}; catalog ids must be "
                            "unique within their table so message "
                            "resolution is deterministic and cannot be "
                            "masked by row order"
                        ),
                    )
                )
            seen.add(media_id)
    return errors


# Maps a recognized messages.csv media_type value to the catalog table and
# id field it must resolve through. Defined once, module-wide, and reused
# by both `_check_media_references`/`_check_media_catalog_id_integrity`
# (catalog-level filesystem/ID checks) and `_check_message_media_resolution`
# (message-level resolution), so the two never diverge into separate
# literal maps.
_MEDIA_CATALOGS: dict[str, tuple[str, str]] = {
    "image": ("images", "image_id"),
    "voice": ("voice_notes", "voice_note_id"),
}


def _build_catalog_file_paths(
    dataset: IngestedDataset,
) -> dict[str, dict[str, str | None]]:
    """Build an id -> file_path lookup for each media catalog, for use by
    message-level resolution.

    IDs that are blank or duplicated within their catalog are excluded from
    the lookup entirely, rather than letting whichever row is read last
    silently overwrite an earlier one in a dict comprehension. A message
    referencing such an id is therefore treated as unresolved in the
    catalog (see `_check_message_media_resolution`'s
    `message_media_catalog_reference` finding) rather than deceptively
    "resolving" based on row order. The catalog-level fatality itself is
    reported independently by `_check_media_catalog_id_integrity`.
    """
    result: dict[str, dict[str, str | None]] = {}
    for media_type, (table_name, id_field) in _MEDIA_CATALOGS.items():
        counts: dict[str, int] = {}
        file_paths: dict[str, str | None] = {}
        for row in dataset[table_name].rows:
            media_id = row.get(id_field)
            if media_id is None:
                continue
            counts[media_id] = counts.get(media_id, 0) + 1
            file_paths[media_id] = row.get("file_path")
        result[media_type] = {
            media_id: file_path
            for media_id, file_path in file_paths.items()
            if counts[media_id] == 1
        }
    return result


def _check_message_media_resolution(dataset: IngestedDataset) -> list[Finding]:
    """Validate that every messages.csv row with media information resolves
    through its applicable catalog (images.csv for media_type=image,
    voice_notes.csv for media_type=voice), and that partial or unsupported
    media fields are rejected rather than silently passed. Does not open or
    decode media files; that is covered separately by
    `_check_media_references`.

    Defense in depth: resolving to a catalog ID is not sufficient. After a
    catalog ID is found, this also confirms the catalog row's file_path is
    non-null, resolves inside the dataset root, and refers to an actual
    file on disk. If not, the message-tied media reference can never
    resolve to a local file, and a fatal finding tied to the message_id is
    produced (independent of `_check_media_references`'s catalog-row-level
    checks, which fire whether or not any message references the row). The
    three failure modes below (blank path / escaping path / missing file)
    are reported under distinct, semantically clear check names rather than
    a single generic condition, so the diagnostic tells you exactly what is
    wrong without needing to re-derive it. None of these diagnostics
    include the message's own `message_text`.

    Because `_build_catalog_file_paths` excludes ambiguous (blank/duplicate)
    catalog ids from its lookup, a message referencing such an id is
    reported here as an ordinary catalog-reference miss
    (`message_media_catalog_reference`) rather than silently resolving via
    row order; the underlying catalog ambiguity is separately fatal via
    `_check_media_catalog_id_integrity`.
    """
    errors: list[Finding] = []
    catalog_file_paths = _build_catalog_file_paths(dataset)
    catalog_ids: dict[str, set[str | None]] = {
        media_type: set(file_paths)
        for media_type, file_paths in catalog_file_paths.items()
    }

    for row in dataset["messages"].rows:
        message_id = row.get("message_id")
        media_type = row.get("media_type")
        media_id = row.get("media_id")

        if media_type is None and media_id is None:
            continue

        if media_type is None or media_id is None:
            errors.append(
                Finding(
                    check="message_media_partial_fields",
                    identifier=message_id,
                    detail=(
                        "messages.csv row has an inconsistent partial media "
                        f"reference: media_type={media_type!r}, "
                        f"media_id={media_id!r} (both or neither must be "
                        "set)"
                    ),
                )
            )
            continue

        if media_type not in _MEDIA_CATALOGS:
            errors.append(
                Finding(
                    check="message_media_unsupported_type",
                    identifier=message_id,
                    detail=(
                        f"messages.csv references unsupported media_type "
                        f"{media_type!r}; expected one of "
                        f"{sorted(_MEDIA_CATALOGS)}"
                    ),
                )
            )
            continue

        if media_id not in catalog_ids[media_type]:
            table_name, id_field = _MEDIA_CATALOGS[media_type]
            errors.append(
                Finding(
                    check="message_media_catalog_reference",
                    identifier=message_id,
                    detail=(
                        f"messages.csv media_type={media_type!r} references "
                        f"media_id {media_id!r} not found in "
                        f"{table_name}.csv.{id_field} (or the id is blank/"
                        "ambiguous in that catalog)"
                    ),
                )
            )
            continue

        # The catalog ID resolves unambiguously; now confirm it actually
        # points to a usable local file. A catalog row with a
        # blank/traversing/missing file_path means the message's media can
        # never be resolved to a local file, even though the ID itself is
        # present in the catalog.
        table_name, id_field = _MEDIA_CATALOGS[media_type]
        file_path = catalog_file_paths[media_type][media_id]
        if file_path is None:
            errors.append(
                Finding(
                    check="message_media_catalog_path_blank",
                    identifier=message_id,
                    detail=(
                        f"messages.csv media_type={media_type!r} "
                        f"media_id={media_id!r} resolves to a "
                        f"{table_name}.csv row with a blank/null file_path; "
                        "the message's media cannot resolve to a local file"
                    ),
                )
            )
            continue

        resolved = _resolve_media_file_path(dataset.root, file_path)
        if resolved is None:
            errors.append(
                Finding(
                    check="message_media_catalog_path_escapes_root",
                    identifier=message_id,
                    detail=(
                        f"messages.csv media_type={media_type!r} "
                        f"media_id={media_id!r} resolves to a "
                        f"{table_name}.csv file_path that escapes the "
                        f"dataset root: {file_path!r}; the message's media "
                        "cannot resolve to a local file"
                    ),
                )
            )
        elif not resolved.is_file():
            errors.append(
                Finding(
                    check="message_media_catalog_file_missing",
                    identifier=message_id,
                    detail=(
                        f"messages.csv media_type={media_type!r} "
                        f"media_id={media_id!r} resolves to a "
                        f"{table_name}.csv file_path that does not exist "
                        f"on disk: {file_path!r}; the message's media "
                        "cannot resolve to a local file"
                    ),
                )
            )

    return errors


def _check_history_user_reference(dataset: IngestedDataset) -> list[Finding]:
    known_user_ids = {row.get("user_id") for row in dataset["users"].rows}
    warnings: list[Finding] = []
    for row in dataset["message_history"].rows:
        user_id = row.get("user_id")
        if user_id is not None and user_id not in known_user_ids:
            warnings.append(
                Finding(
                    check="history_user_reference",
                    identifier=row.get("message_id"),
                    detail=(
                        f"message_history.csv references unknown user_id {user_id!r}"
                    ),
                )
            )
    return warnings


def _check_history_sender_reference(dataset: IngestedDataset) -> list[Finding]:
    known_user_ids = {row.get("user_id") for row in dataset["users"].rows}
    warnings: list[Finding] = []
    for row in dataset["message_history"].rows:
        sender_user_id = row.get("sender_user_id")
        if sender_user_id is not None and sender_user_id not in known_user_ids:
            warnings.append(
                Finding(
                    check="history_sender_reference",
                    identifier=row.get("message_id"),
                    detail=(
                        "message_history.csv references unknown "
                        f"sender_user_id {sender_user_id!r}"
                    ),
                )
            )
    return warnings


def _check_history_group_reference(dataset: IngestedDataset) -> list[Finding]:
    known_group_ids = {row.get("group_id") for row in dataset["groups"].rows}
    warnings: list[Finding] = []
    for row in dataset["message_history"].rows:
        group_id = row.get("group_id")
        if group_id is not None and group_id not in known_group_ids:
            warnings.append(
                Finding(
                    check="history_group_reference",
                    identifier=row.get("message_id"),
                    detail=(
                        f"message_history.csv references unknown group_id {group_id!r}"
                    ),
                )
            )
    return warnings


def _check_history_business_reference(dataset: IngestedDataset) -> list[Finding]:
    known_business_ids = {
        row.get("business_id") for row in dataset["business_accounts"].rows
    }
    warnings: list[Finding] = []
    for row in dataset["message_history"].rows:
        business_id = row.get("business_id")
        if business_id is not None and business_id not in known_business_ids:
            warnings.append(
                Finding(
                    check="history_business_reference",
                    identifier=row.get("message_id"),
                    detail=(
                        "message_history.csv references unknown business_id "
                        f"{business_id!r}"
                    ),
                )
            )
    return warnings


def _check_group_member_references(dataset: IngestedDataset) -> list[Finding]:
    known_group_ids = {row.get("group_id") for row in dataset["groups"].rows}
    known_user_ids = {row.get("user_id") for row in dataset["users"].rows}
    warnings: list[Finding] = []
    for row in dataset["group_members"].rows:
        group_id = row.get("group_id")
        user_id = row.get("user_id")
        identifier = f"{group_id}:{user_id}"
        if group_id is not None and group_id not in known_group_ids:
            warnings.append(
                Finding(
                    check="group_member_group_reference",
                    identifier=identifier,
                    detail=(
                        f"group_members.csv references unknown group_id {group_id!r}"
                    ),
                )
            )
        if user_id is not None and user_id not in known_user_ids:
            warnings.append(
                Finding(
                    check="group_member_user_reference",
                    identifier=identifier,
                    detail=(
                        f"group_members.csv references unknown user_id {user_id!r}"
                    ),
                )
            )
    return warnings


def _check_user_business_history_references(dataset: IngestedDataset) -> list[Finding]:
    known_user_ids = {row.get("user_id") for row in dataset["users"].rows}
    known_business_ids = {
        row.get("business_id") for row in dataset["business_accounts"].rows
    }
    warnings: list[Finding] = []
    for row in dataset["user_business_history"].rows:
        user_id = row.get("user_id")
        business_id = row.get("business_id")
        identifier = f"{user_id}:{business_id}"
        if user_id is not None and user_id not in known_user_ids:
            warnings.append(
                Finding(
                    check="user_business_history_user_reference",
                    identifier=identifier,
                    detail=(
                        "user_business_history.csv references unknown "
                        f"user_id {user_id!r}"
                    ),
                )
            )
        if business_id is not None and business_id not in known_business_ids:
            warnings.append(
                Finding(
                    check="user_business_history_business_reference",
                    identifier=identifier,
                    detail=(
                        "user_business_history.csv references unknown "
                        f"business_id {business_id!r}"
                    ),
                )
            )
    return warnings


def _check_message_event_user_reference(dataset: IngestedDataset) -> list[Finding]:
    known_user_ids = {row.get("user_id") for row in dataset["users"].rows}
    warnings: list[Finding] = []
    for row in dataset["message_events"].rows:
        user_id = row.get("user_id")
        if user_id is not None and user_id not in known_user_ids:
            warnings.append(
                Finding(
                    check="message_event_user_reference",
                    identifier=row.get("message_id"),
                    detail=(
                        f"message_events.csv references unknown user_id {user_id!r}"
                    ),
                )
            )
    return warnings


def _check_daily_notification_summary_user_reference(
    dataset: IngestedDataset,
) -> list[Finding]:
    known_user_ids = {row.get("user_id") for row in dataset["users"].rows}
    warnings: list[Finding] = []
    for row in dataset["daily_notification_summary"].rows:
        user_id = row.get("user_id")
        if user_id is not None and user_id not in known_user_ids:
            warnings.append(
                Finding(
                    check="daily_notification_summary_user_reference",
                    identifier=user_id,
                    detail=(
                        "daily_notification_summary.csv references unknown "
                        f"user_id {user_id!r}"
                    ),
                )
            )
    return warnings


def _check_event_history_reference(dataset: IngestedDataset) -> list[Finding]:
    known_history_ids = {row.get("message_id") for row in dataset["message_history"].rows}
    warnings: list[Finding] = []
    for row in dataset["message_events"].rows:
        message_id = row.get("message_id")
        if message_id is not None and message_id not in known_history_ids:
            warnings.append(
                Finding(
                    check="event_history_reference",
                    identifier=message_id,
                    detail=(
                        "message_events.csv references a message_id absent "
                        f"from message_history.csv: {message_id!r}"
                    ),
                )
            )
    return warnings


def validate_dataset(dataset: IngestedDataset) -> ValidationReport:
    """Validate cross-file relationships and structural invariants of an
    already-ingested participant-facing dataset. Returns a report
    distinguishing fatal errors from non-fatal warnings."""
    errors: list[Finding] = []
    warnings: list[Finding] = []

    errors.extend(_check_unique_incoming_message_ids(dataset))
    errors.extend(_check_incoming_message_id_format(dataset))
    errors.extend(_check_message_user_reference(dataset))
    errors.extend(_check_message_sender_reference(dataset))
    errors.extend(_check_message_business_reference(dataset))
    errors.extend(_check_media_references(dataset))
    errors.extend(_check_media_catalog_id_integrity(dataset))
    errors.extend(_check_message_media_resolution(dataset))
    warnings.extend(_check_message_group_reference(dataset))
    warnings.extend(_check_history_user_reference(dataset))
    warnings.extend(_check_history_sender_reference(dataset))
    warnings.extend(_check_history_group_reference(dataset))
    warnings.extend(_check_history_business_reference(dataset))
    warnings.extend(_check_group_member_references(dataset))
    warnings.extend(_check_user_business_history_references(dataset))
    warnings.extend(_check_message_event_user_reference(dataset))
    warnings.extend(_check_daily_notification_summary_user_reference(dataset))
    warnings.extend(_check_event_history_reference(dataset))

    return ValidationReport(errors=tuple(errors), warnings=tuple(warnings))
