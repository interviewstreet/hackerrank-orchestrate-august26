"""Command-line entry point for the offline batch router.

The executable pipeline is deliberately thin:

1. load and validate the participant dataset;
2. route every incoming message;
3. validate the in-memory predictions;
4. write and re-validate the exact submission CSV; and
5. optionally export richer JSONL decision traces for development.

Keeping orchestration here and domain logic in separate modules makes each stage
easier to test and replace in later slices.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from baseline import route_messages
from config import default_dataset_path
from data_loader import DatasetError, load_dataset
from decision_trace import write_decision_traces
from output_validator import OutputValidationError, validate_output_file, validate_predictions, write_output


def build_parser() -> argparse.ArgumentParser:
    """Define the stable CLI used by both development and final submission runs."""

    parser = argparse.ArgumentParser(description="Generate Message Notification Router predictions.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=default_dataset_path(),
        help="Path to the participant-facing dataset directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output.csv"),
        help="Destination CSV path.",
    )
    parser.add_argument(
        "--trace-output",
        type=Path,
        default=None,
        help="Optional JSONL path for per-message decision traces.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        # The DatasetBundle is the validated, indexed in-memory view consumed by
        # every later stage. Downstream modules should not reread CSV files.
        bundle = load_dataset(args.dataset)

        # route_messages returns both the exact submission row and a richer
        # trace. The CSV stays small while the trace remains available for
        # debugging, evaluation and architecture review.
        results = route_messages(bundle, bundle.messages)
        predictions = [result.prediction for result in results]

        # Validate twice: first the Python objects, then the serialized CSV.
        # This catches both decision errors and output-format mistakes.
        validate_predictions(
            predictions,
            expected_message_ids=[message.message_id for message in bundle.messages],
            valid_evidence_ids=set(bundle.history_by_id),
            bundle=bundle,
        )
        write_output(args.output, predictions)
        validate_output_file(args.output, bundle)

        if args.trace_output is not None:
            write_decision_traces(args.trace_output, [result.trace for result in results])
    except (DatasetError, OutputValidationError) as exc:
        print(f"ERROR: {exc}")
        return 1

    actions = Counter(prediction.action for prediction in predictions)
    types = Counter(prediction.message_type for prediction in predictions)
    evidence_count = sum(bool(prediction.evidence_message_ids) for prediction in predictions)
    print(f"Wrote {len(predictions)} predictions to {args.output.resolve()}")
    if args.trace_output is not None:
        print(f"Wrote {len(results)} decision traces to {args.trace_output.resolve()}")
    print(f"Predictions with historical evidence: {evidence_count}/{len(predictions)}")
    print("Actions:", ", ".join(f"{key}={value}" for key, value in sorted(actions.items())))
    print("Top message types:", ", ".join(f"{key}={value}" for key, value in types.most_common(5)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
