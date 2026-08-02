"""Provider-neutral CLI entry point for the Message Notification Router.

`code/main.py` is a thin orchestration boundary only: it parses arguments
(standard-library `argparse`, zero runtime dependencies), configures
application logging, calls the existing `router.*` public APIs in the
documented order, maps expected failures to safe, concise diagnostics and
non-zero exit codes, and writes only the requested output/handoff targets.
No classification, policy, or output-writing logic is implemented here --
see `router.ingestion`, `router.validation`, `router.context`,
`router.classification`, `router.policy`, and `router.output`.

Commands:

    uv run python code/main.py validate --dataset-path PATH

    uv run python code/main.py run \\
        --dataset-path PATH \\
        [--output-path PATH]            # default: ./output.csv
        [--policy-file policy.json]
        [--routing-handoff-path handoff.jsonl]
        [--log-file router.log]
        [--verbose]
        [--overwrite]

Exit codes:
    0  success (validate passed / run completed)
    2  invalid CLI usage (argparse's own behavior)
    1  an expected input/policy/output/filesystem contract failure

stdout is reserved for `--help` (argparse's own behavior) and is otherwise
unused: no CSV/JSONL record content and no diagnostic text is ever printed
to stdout. All diagnostics go to stderr and, if `--log-file` is given, to
that file as well (see `router.logging`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from router.classification import classify_signals
from router.context import ContextError, assemble_context
from router.ingestion import IngestionError, ingest_dataset
from router.logging import configure_logging
from router.models import SubmissionRecord
from router.output import (
    ALLOWED_POLICY_BASIS,
    HANDOFF_SCHEMA_VERSION,
    HandoffRecord,
    HandoffValidationError,
    OutputValidationError,
    write_handoff_jsonl,
    write_submission_csv,
)
from router.policy import DEFAULT_POLICY, Policy, PolicyError, evaluate_context, load_policy_mapping

_DEFAULT_OUTPUT_PATH = "output.csv"


class CLIError(Exception):
    """Raised for a CLI-level contract failure that is not itself already
    one of the underlying `router.*` module's own exception types (e.g. an
    existing output/handoff target present without `--overwrite`, or a
    policy file that cannot be read/parsed as JSON)."""


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Provider-neutral Message Notification Router CLI: validate "
            "the participant-facing dataset contract, or run deterministic "
            "routing evaluation and write the required output.csv."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser(
        "validate", help="Validate the participant-facing dataset contract only."
    )
    validate_parser.add_argument(
        "--dataset-path", required=True, help="Path to the dataset root directory."
    )

    run_parser = subparsers.add_parser(
        "run", help="Ingest, validate, evaluate, and write output.csv."
    )
    run_parser.add_argument(
        "--dataset-path", required=True, help="Path to the dataset root directory."
    )
    run_parser.add_argument(
        "--output-path",
        default=_DEFAULT_OUTPUT_PATH,
        help=f"Submission CSV output path (default: {_DEFAULT_OUTPUT_PATH!r} in the current directory).",
    )
    run_parser.add_argument(
        "--policy-file", default=None, help="Optional JSON policy override file."
    )
    run_parser.add_argument(
        "--routing-handoff-path",
        default=None,
        help="Optional JSONL internal routing handoff output path.",
    )
    run_parser.add_argument(
        "--log-file", default=None, help="Optional application log file path."
    )
    run_parser.add_argument(
        "--verbose", action="store_true", help="Increase application log verbosity."
    )
    run_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing output/handoff target.",
    )

    return parser


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


def _cmd_validate(args: argparse.Namespace) -> int:
    logger = configure_logging(log_file=None, verbose=False)
    logger.info("validate: loading dataset from %s", args.dataset_path)

    dataset = ingest_dataset(args.dataset_path)
    report = validate_dataset_or_raise(dataset)

    for warning in report.warnings:
        logger.warning("validation warning [%s] %s: %s", warning.check, warning.identifier, warning.detail)

    logger.info(
        "validate: success (%d warning(s), 0 fatal error(s))", len(report.warnings)
    )
    return 0


def validate_dataset_or_raise(dataset):
    from router.validation import ValidationReport, validate_dataset

    report: ValidationReport = validate_dataset(dataset)
    if report.is_fatal:
        detail = "; ".join(
            f"[{finding.check}] {finding.identifier}: {finding.detail}" for finding in report.errors
        )
        raise CLIError(f"dataset validation failed with {len(report.errors)} fatal error(s): {detail}")
    return report


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def _load_policy(policy_file: str | None) -> Policy:
    if policy_file is None:
        return DEFAULT_POLICY
    path = Path(policy_file)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CLIError(f"could not read policy file {policy_file!r}: {exc}") from exc
    try:
        mapping = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise CLIError(f"policy file {policy_file!r} is not valid JSON: {exc}") from exc
    return load_policy_mapping(mapping)


def _preflight_target(path: Path, overwrite: bool, kind: str) -> None:
    if path.exists() and not overwrite:
        raise CLIError(
            f"{kind} target already exists at {path}; pass --overwrite to replace it"
        )


_RISK_TRUST_LOW_THRESHOLD = 0.34
_RISK_TRUST_HIGH_THRESHOLD = 0.67


def _bucket_level(value: float) -> str:
    """Deterministically bucket a `[0, 1]` classification score into the
    coarse `low`/`medium`/`high` handoff vocabulary."""
    if value < _RISK_TRUST_LOW_THRESHOLD:
        return "low"
    if value < _RISK_TRUST_HIGH_THRESHOLD:
        return "medium"
    return "high"


def _derive_policy_basis(signals, context, policy: Policy, message_type: str) -> str:
    """Deterministically label which named policy rule (see the
    documented rule ordering in `router.policy`) is consistent with the
    already-decided action, for the safe bounded `policy_basis` handoff
    field. This mirrors `router.policy`'s own documented, public rule
    ordering using only already-public typed fields (context/signals/
    policy) -- it never re-decides the action or message_type themselves.
    """
    if message_type in {"scam", "spam"}:
        return "scam_spam_action"
    if message_type == "urgent":
        return "urgent_action"

    override = policy.user_overrides.get(context.user_id)
    if override is not None and signals.topic in override.topics:
        return "user_override"

    if signals.topic == "promotion":
        opted_in = context.relationship is not None and context.relationship.allows_promotions
        return "promotion_opted_in_action" if opted_in else "promotion_opted_out_action"

    if (
        message_type in {"payment", "business_update"}
        and context.business is not None
        and context.business.verified
    ):
        return "trusted_business_action"

    if context.group is not None and context.group.muted_by_user:
        return "muted_group_action"

    if context.user_dnd_window:
        return "dnd_action"

    return "baseline_action"


def _correlation_id_for(message_id: str) -> str:
    """A short, opaque, deterministic token derived from `message_id` --
    never the raw id itself, never any other raw content -- used only to
    correlate a handoff record with its originating message."""
    return hashlib.sha256(message_id.encode("utf-8")).hexdigest()[:32]


def _cmd_run(args: argparse.Namespace) -> int:
    logger = configure_logging(log_file=args.log_file, verbose=args.verbose)
    logger.info("run: loading dataset from %s", args.dataset_path)

    dataset = ingest_dataset(args.dataset_path)
    report = validate_dataset_or_raise(dataset)
    for warning in report.warnings:
        logger.warning("validation warning [%s] %s: %s", warning.check, warning.identifier, warning.detail)

    policy = _load_policy(args.policy_file)

    output_path = Path(args.output_path)
    handoff_path = Path(args.routing_handoff_path) if args.routing_handoff_path else None

    # Preflight: reject an existing output/handoff target before any
    # evaluation or writing happens, so a rejected run never leaves a
    # partial artifact pair.
    _preflight_target(output_path, args.overwrite, "output")
    if handoff_path is not None:
        _preflight_target(handoff_path, args.overwrite, "routing handoff")

    incoming_ids = [
        row["message_id"] for row in dataset["messages"].rows if row.get("message_id") is not None
    ]
    history_ids = {
        row["message_id"] for row in dataset["message_history"].rows if row.get("message_id") is not None
    }

    submission_records: list[SubmissionRecord] = []
    handoff_records: list[HandoffRecord] = []

    for row in dataset["messages"].rows:
        message_id = row.get("message_id")
        if message_id is None:
            continue
        media_type = row.get("media_type")
        media_id = row.get("media_id")

        context = assemble_context(dataset, message_id)
        signals = classify_signals(context, media_type=media_type, media_id=media_id)
        assessment = evaluate_context(context, policy=policy, media_type=media_type, media_id=media_id)

        submission_records.append(
            SubmissionRecord(
                message_id=message_id,
                action=assessment.action,
                message_type=assessment.message_type,
                reason=assessment.rationale,
                confidence=assessment.confidence,
                evidence_message_ids=assessment.evidence_message_ids,
            )
        )

        if handoff_path is not None:
            policy_basis = _derive_policy_basis(signals, context, policy, assessment.message_type)
            assert policy_basis in ALLOWED_POLICY_BASIS
            handoff_records.append(
                HandoffRecord(
                    schema_version=HANDOFF_SCHEMA_VERSION,
                    message_id=message_id,
                    top_level_domain=signals.domain,
                    topic_tags=(signals.topic,),
                    action=assessment.action,
                    message_type=assessment.message_type,
                    confidence=assessment.confidence,
                    risk_level=_bucket_level(signals.risk),
                    trust_level=_bucket_level(signals.trust),
                    policy_basis=policy_basis,
                    correlation_id=_correlation_id_for(message_id),
                )
            )

    logger.info(
        "run: evaluated %d message(s); writing output to %s", len(submission_records), output_path
    )
    write_submission_csv(submission_records, incoming_ids, history_ids, output_path)

    if handoff_path is not None:
        logger.info("run: writing routing handoff to %s", handoff_path)
        write_handoff_jsonl(handoff_records, handoff_path)

    logger.info("run: complete")
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_EXPECTED_ERRORS = (
    IngestionError,
    ContextError,
    PolicyError,
    OutputValidationError,
    HandoffValidationError,
    CLIError,
    OSError,
)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)  # argparse itself exits 2 on bad usage.

    try:
        if args.command == "validate":
            return _cmd_validate(args)
        if args.command == "run":
            return _cmd_run(args)
        parser.error(f"unknown command {args.command!r}")
        return 2  # unreachable: parser.error() always raises SystemExit.
    except _EXPECTED_ERRORS as exc:
        logger = configure_logging(
            log_file=getattr(args, "log_file", None), verbose=getattr(args, "verbose", False)
        )
        logger.error("%s: %s", type(exc).__name__, exc)
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - defense in depth only
        # A truly unexpected failure still must not leak a traceback or
        # print anything to stdout; report a safe, concise diagnostic.
        print(f"error: unexpected failure ({type(exc).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
