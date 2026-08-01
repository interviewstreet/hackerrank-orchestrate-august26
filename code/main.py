from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from baseline import predict_messages
from config import default_dataset_path
from data_loader import DatasetError, load_dataset
from output_validator import OutputValidationError, validate_output_file, validate_predictions, write_output


def build_parser() -> argparse.ArgumentParser:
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
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        bundle = load_dataset(args.dataset)
        predictions = predict_messages(bundle, bundle.messages)
        validate_predictions(
            predictions,
            expected_message_ids=[message.message_id for message in bundle.messages],
            valid_evidence_ids=set(bundle.history_by_id),
        )
        write_output(args.output, predictions)
        validate_output_file(args.output, bundle)
    except (DatasetError, OutputValidationError) as exc:
        print(f"ERROR: {exc}")
        return 1

    actions = Counter(prediction.action for prediction in predictions)
    types = Counter(prediction.message_type for prediction in predictions)
    print(f"Wrote {len(predictions)} predictions to {args.output.resolve()}")
    print("Actions:", ", ".join(f"{key}={value}" for key, value in sorted(actions.items())))
    print("Top message types:", ", ".join(f"{key}={value}" for key, value in types.most_common(5)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
