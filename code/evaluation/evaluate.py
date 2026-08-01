"""
Evaluation Script

Validates output.csv against the expected schema and dataset/messages.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def main() -> int:
    """Run evaluation and return exit code."""
    dataset_dir = Path("dataset")
    messages_path = dataset_dir / "messages.csv"
    output_path = dataset_dir / "output.csv"

    errors = []
    warnings = []

    # Check files exist
    if not messages_path.exists():
        print(f"ERROR: {messages_path} not found")
        return 1
    if not output_path.exists():
        print(f"ERROR: {output_path} not found")
        return 1

    # Load data
    messages_df = pd.read_csv(messages_path)
    output_df = pd.read_csv(output_path)

    print("=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)

    # 1. Validate schema
    required_columns = [
        "message_id", "action", "message_type",
        "reason", "confidence", "evidence_message_ids"
    ]
    missing_cols = set(required_columns) - set(output_df.columns)
    if missing_cols:
        errors.append(f"Missing columns: {missing_cols}")
    extra_cols = set(output_df.columns) - set(required_columns)
    if extra_cols:
        warnings.append(f"Extra columns: {extra_cols}")

    print(f"\nSchema: {len(output_df.columns)} columns")
    print(f"  Required: {len(required_columns) - len(missing_cols)}/{len(required_columns)}")
    if missing_cols:
        print(f"  Missing: {missing_cols}")

    # 2. Verify message_id coverage
    expected_ids = set(messages_df["message_id"])
    output_ids = output_df["message_id"].tolist()
    output_ids_set = set(output_ids)

    missing_ids = expected_ids - output_ids_set
    extra_ids = output_ids_set - expected_ids
    duplicates = [mid for mid in output_ids if output_ids.count(mid) > 1]
    duplicate_set = set(duplicates)

    print(f"\nMessage Coverage:")
    print(f"  Expected: {len(expected_ids)}")
    print(f"  Found: {len(output_ids_set)}")

    if missing_ids:
        errors.append(f"Missing {len(missing_ids)} message_ids")
        print(f"  Missing IDs: {sorted(missing_ids)[:10]}{'...' if len(missing_ids) > 10 else ''}")

    if extra_ids:
        errors.append(f"Extra {len(extra_ids)} message_ids not in messages.csv")
        print(f"  Extra IDs: {sorted(extra_ids)[:10]}{'...' if len(extra_ids) > 10 else ''}")

    if duplicate_set:
        errors.append(f"Duplicate {len(duplicate_set)} message_ids")
        print(f"  Duplicate IDs: {sorted(duplicate_set)[:10]}{'...' if len(duplicate_set) > 10 else ''}")
    else:
        print("  Duplicates: None")

    # 3. Verify action values
    valid_actions = {"notify", "digest", "mute"}
    actions = output_df["action"].unique()
    invalid_actions = set(actions) - valid_actions

    print(f"\nAction Validation:")
    if invalid_actions:
        errors.append(f"Invalid actions: {invalid_actions}")
        print(f"  Invalid: {invalid_actions}")
    else:
        print("  All actions valid")

    # Action counts
    action_counts = output_df["action"].value_counts()
    print(f"\nAction Distribution:")
    for action in ["notify", "digest", "mute"]:
        count = action_counts.get(action, 0)
        pct = (count / len(output_df)) * 100 if len(output_df) > 0 else 0
        print(f"  {action}: {count} ({pct:.1f}%)")

    # 4. Verify confidence range
    confidence = output_df["confidence"]
    conf_min = confidence.min()
    conf_max = confidence.max()
    conf_mean = confidence.mean()
    conf_std = confidence.std()

    out_of_range = ((confidence < 0) | (confidence > 1)).sum()

    print(f"\nConfidence Statistics:")
    print(f"  Min: {conf_min:.3f}")
    print(f"  Max: {conf_max:.3f}")
    print(f"  Mean: {conf_mean:.3f}")
    print(f"  Std: {conf_std:.3f}")

    if out_of_range > 0:
        errors.append(f"{out_of_range} confidence values outside [0,1]")
        print(f"  Out of range: {out_of_range}")
    else:
        print("  Range: Valid [0,1]")

    # 5. Message type distribution
    type_counts = output_df["message_type"].value_counts()
    print(f"\nMessage Types:")
    for msg_type, count in type_counts.items():
        print(f"  {msg_type}: {count}")

    # 6. Reason distribution
    reason_counts = output_df["reason"].value_counts()
    print(f"\nReasons:")
    for reason, count in reason_counts.items():
        print(f"  {reason}: {count}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total Messages: {len(output_df)}")
    print(f"Errors: {len(errors)}")
    print(f"Warnings: {len(warnings)}")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")

    if warnings:
        print("\nWARNINGS:")
        for w in warnings:
            print(f"  - {w}")

    if errors:
        print("\nRESULT: FAILED")
        return 1
    else:
        print("\nRESULT: PASSED")
        return 0


if __name__ == "__main__":
    sys.exit(main())
