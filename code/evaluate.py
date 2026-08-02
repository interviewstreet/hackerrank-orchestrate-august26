"""System-level evaluation against the solved sample messages.

The evaluator uses the same prediction path as the real batch run. It reports
classification/routing quality, confidence diagnostics and evidence retrieval
quality without adding sample-specific shortcuts to the router.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from math import sqrt
from pathlib import Path

from baseline import predict_messages
from config import default_dataset_path
from data_loader import load_dataset, message_from_row


def _accuracy(expected: list[str], predicted: list[str]) -> float:
    if not expected:
        return 0.0
    return sum(left == right for left, right in zip(expected, predicted, strict=True)) / len(expected)


def _macro_f1(expected: list[str], predicted: list[str], labels: set[str]) -> float:
    """Average per-label F1 so common classes cannot dominate the result."""

    scores: list[float] = []
    for label in sorted(labels):
        tp = sum(e == label and p == label for e, p in zip(expected, predicted, strict=True))
        fp = sum(e != label and p == label for e, p in zip(expected, predicted, strict=True))
        fn = sum(e == label and p != label for e, p in zip(expected, predicted, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


def _confusion(expected: list[str], predicted: list[str]) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for expected_value, predicted_value in zip(expected, predicted, strict=True):
        matrix[expected_value][predicted_value] += 1
    return {key: dict(value) for key, value in matrix.items()}


def _print_confusion(title: str, matrix: dict[str, dict[str, int]]) -> None:
    print(f"\n{title}")
    for expected, predictions in sorted(matrix.items()):
        formatted = ", ".join(f"{label}:{count}" for label, count in sorted(predictions.items()))
        print(f"  expected {expected:<16} -> {formatted}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the deterministic baseline on sample_messages.csv.")
    parser.add_argument("--dataset", type=Path, default=default_dataset_path())
    args = parser.parse_args()

    bundle = load_dataset(args.dataset)
    sample_messages = [message_from_row(row) for row in bundle.sample_rows]
    predictions = predict_messages(bundle, sample_messages)

    expected_actions = [row["action"] for row in bundle.sample_rows]
    expected_types = [row["message_type"] for row in bundle.sample_rows]
    predicted_actions = [prediction.action for prediction in predictions]
    predicted_types = [prediction.message_type for prediction in predictions]

    action_accuracy = _accuracy(expected_actions, predicted_actions)
    type_accuracy = _accuracy(expected_types, predicted_types)

    # Joint correctness is intentionally strict: both the routing action and
    # semantic message type must be right for the prediction to count.
    joint_correct = [
        action_expected == action_predicted and type_expected == type_predicted
        for action_expected, action_predicted, type_expected, type_predicted in zip(
            expected_actions, predicted_actions, expected_types, predicted_types, strict=True
        )
    ]
    joint_accuracy = sum(joint_correct) / len(joint_correct)

    # The Brier-style diagnostic penalizes confident wrong joint predictions.
    # Current confidence values are still heuristic, so treat this as a trend
    # metric rather than formal statistical calibration.
    brier = sum(
        (prediction.confidence - float(correct)) ** 2
        for prediction, correct in zip(predictions, joint_correct, strict=True)
    ) / len(predictions)
    rmse = sqrt(brier)

    print(f"Samples: {len(predictions)}")
    print(f"Action accuracy:       {action_accuracy:.3f}")
    print(
        f"Action macro F1:       "
        f"{_macro_f1(expected_actions, predicted_actions, set(expected_actions) | set(predicted_actions)):.3f}"
    )
    print(f"Message-type accuracy: {type_accuracy:.3f}")
    print(
        f"Message-type macro F1: "
        f"{_macro_f1(expected_types, predicted_types, set(expected_types) | set(predicted_types)):.3f}"
    )
    print(f"Joint accuracy:        {joint_accuracy:.3f}")
    print(f"Joint Brier score:     {brier:.3f}")
    print(f"Joint confidence RMSE: {rmse:.3f}")

    # Evidence has its own evaluation because a correct action can still cite
    # weak history, and a good retriever may return a relevant subset rather
    # than the exact reference set supplied by the sample.
    expected_evidence = [
        tuple() if row["evidence_message_ids"] == "none" else tuple(row["evidence_message_ids"].split(";"))
        for row in bundle.sample_rows
    ]
    predicted_evidence = [prediction.evidence_message_ids for prediction in predictions]
    evidence_targets = [index for index, ids in enumerate(expected_evidence) if ids]
    evidence_hit_rate = (
        sum(bool(set(expected_evidence[index]) & set(predicted_evidence[index])) for index in evidence_targets)
        / len(evidence_targets)
        if evidence_targets
        else 0.0
    )
    evidence_exact = sum(
        set(expected) == set(predicted)
        for expected, predicted in zip(expected_evidence, predicted_evidence, strict=True)
    ) / len(predictions)
    expected_none = [index for index, ids in enumerate(expected_evidence) if not ids]
    none_accuracy = (
        sum(not predicted_evidence[index] for index in expected_none) / len(expected_none)
        if expected_none
        else 0.0
    )
    print(f"Evidence hit rate:      {evidence_hit_rate:.3f}")
    print(f"Evidence exact match:   {evidence_exact:.3f}")
    print(f"Evidence-none accuracy: {none_accuracy:.3f}")

    _print_confusion("Action confusion", _confusion(expected_actions, predicted_actions))
    _print_confusion("Message-type confusion", _confusion(expected_types, predicted_types))

    errors = []
    for row, prediction in zip(bundle.sample_rows, predictions, strict=True):
        if row["action"] != prediction.action or row["message_type"] != prediction.message_type:
            errors.append(
                (
                    row["message_id"],
                    f"{row['action']}/{row['message_type']}",
                    f"{prediction.action}/{prediction.message_type}",
                    prediction.confidence,
                )
            )
    print(f"\nErrors ({len(errors)}):")
    for message_id, expected, predicted, confidence in errors:
        print(f"  {message_id}: expected={expected}, predicted={predicted}, confidence={confidence:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
