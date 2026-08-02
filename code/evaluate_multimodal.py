"""Evaluate the API-backed multimodal path against solved sample messages."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from baseline import predict_messages
from config import default_dataset_path
from data_loader import DatasetError, load_dataset, message_from_row
from evaluate import _accuracy, _macro_f1
from media_cache import JsonMediaCache
from media_normalizer import MediaNormalizationError, normalize_messages
from openai_media_provider import OpenAIMediaProvider


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate multimodal normalization on sample messages.")
    parser.add_argument("--dataset", type=Path, default=default_dataset_path())
    parser.add_argument("--media-cache", type=Path, default=Path(".cache/media_normalization.json"))
    parser.add_argument("--refresh-media-cache", action="store_true")
    parser.add_argument("--required", action="store_true")
    args = parser.parse_args()

    try:
        bundle = load_dataset(args.dataset)
        sample_messages = [message_from_row(row) for row in bundle.sample_rows]
        provider = OpenAIMediaProvider() if os.getenv("OPENAI_API_KEY") else None
        if args.required and provider is None:
            raise MediaNormalizationError("OPENAI_API_KEY is required for --required")
        normalized = normalize_messages(
            bundle,
            sample_messages,
            provider=provider,
            cache=JsonMediaCache(args.media_cache),
            refresh_cache=args.refresh_media_cache,
            required=args.required,
        )
    except (DatasetError, MediaNormalizationError) as exc:
        # Expected configuration/provider failures should be concise and actionable rather
        # than dumping an internal Python traceback on the person running the evaluation.
        print(f"ERROR: {exc}")
        return 1

    predictions = predict_messages(bundle, [result.message for result in normalized])
    expected_actions = [row["action"] for row in bundle.sample_rows]
    expected_types = [row["message_type"] for row in bundle.sample_rows]
    predicted_actions = [prediction.action for prediction in predictions]
    predicted_types = [prediction.message_type for prediction in predictions]
    joint = [
        expected_action == predicted_action and expected_type == predicted_type
        for expected_action, predicted_action, expected_type, predicted_type in zip(
            expected_actions,
            predicted_actions,
            expected_types,
            predicted_types,
            strict=True,
        )
    ]
    print(f"Samples: {len(predictions)}")
    print(f"Action accuracy:        {_accuracy(expected_actions, predicted_actions):.3f}")
    print(
        "Action macro F1:        "
        f"{_macro_f1(expected_actions, predicted_actions, set(expected_actions) | set(predicted_actions)):.3f}"
    )
    print(f"Message-type accuracy:  {_accuracy(expected_types, predicted_types):.3f}")
    print(
        "Message-type macro F1:  "
        f"{_macro_f1(expected_types, predicted_types, set(expected_types) | set(predicted_types)):.3f}"
    )
    print(f"Joint accuracy:         {sum(joint) / len(joint):.3f}")
    media_results = [result for result in normalized if result.content.media_type]
    print(
        "Sample media normalized: "
        f"{sum(result.content.status in {'normalized', 'cached'} for result in media_results)}/{len(media_results)}"
    )
    for row, prediction, normalization in zip(bundle.sample_rows, predictions, normalized, strict=True):
        if row["action"] != prediction.action or row["message_type"] != prediction.message_type:
            print(
                f"  {row['message_id']}: expected={row['action']}/{row['message_type']}, "
                f"predicted={prediction.action}/{prediction.message_type}, "
                f"normalization={normalization.content.status}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
