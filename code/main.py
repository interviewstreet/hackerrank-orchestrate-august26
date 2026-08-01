"""Terminal entry point for the Message Notification Router."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from notification_router.config import Settings
from notification_router.data import build_indexes, load_dataset
from notification_router.data.validators import validate_dataset_contract
from notification_router.output import (
    validate_output_file,
    write_decision_traces,
    write_output_csv,
)
from notification_router.pipeline import build_production_router, predict_target_messages


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(description="Route multimodal WhatsApp messages.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Validate the local environment and dataset contract, then exit.",
    )
    mode.add_argument(
        "--validate-output",
        type=Path,
        metavar="PATH",
        help="Validate an existing output CSV without generating predictions.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="PATH",
        help="Output path; defaults to output.csv in the repository root.",
    )
    parser.add_argument(
        "--traces",
        type=Path,
        metavar="PATH",
        help="Optional JSONL path for inspectable per-message decision traces.",
    )
    return parser


def main() -> int:
    """Run the requested command."""
    args = build_parser().parse_args()
    settings = Settings.from_environment()
    contract_report = validate_dataset_contract(settings)
    tables = load_dataset(settings)
    indexes = build_indexes(tables, settings)

    if args.check:
        contract_report.update(
            {
                "normalized_tables": 13,
                "target_contexts": len(indexes.target_messages),
                "sample_contexts": len(indexes.sample_messages),
                "historical_messages": len(indexes.historical_messages),
            }
        )
        print(json.dumps(contract_report, indent=2, sort_keys=True))
        return 0

    if args.validate_output:
        report = validate_output_file(args.validate_output, tables, indexes)
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        return 0

    output_path = args.output or settings.repo_root / "output.csv"
    started = perf_counter()
    router = build_production_router(settings, indexes)
    result = predict_target_messages(tables, indexes, router)
    output_report = write_output_csv(
        output_path,
        result.predictions,
        tables,
        indexes,
    )
    if args.traces:
        write_decision_traces(args.traces, result.traces)
    media_signals = [
        signal for signal in result.media_signals if signal.media_type != "text"
    ]
    report = output_report.to_dict()
    report.update(
        {
            "runtime_seconds": round(perf_counter() - started, 6),
            "media_rows": len(media_signals),
            "media_statuses": dict(
                sorted(Counter(signal.status for signal in media_signals).items())
            ),
            "media_cache_hits": sum(signal.cache_hit for signal in media_signals),
            "media_conflicts": sum(signal.conflict for signal in media_signals),
            "decision_traces": len(result.traces),
            "trace_path": str(args.traces.resolve()) if args.traces else None,
        }
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
