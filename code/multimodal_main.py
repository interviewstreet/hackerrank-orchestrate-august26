"""Opt-in multimodal entry point layered over the existing evidence-aware router."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

from baseline import route_messages
from config import default_dataset_path
from data_loader import DatasetError, load_dataset
from decision_trace import write_decision_traces
from media_cache import JsonMediaCache
from media_normalizer import (
    MediaNormalizationError,
    NormalizationResult,
    normalize_messages,
    write_normalization_traces,
)
from openai_media_provider import OpenAIMediaProvider
from output_validator import OutputValidationError, validate_output_file, validate_predictions, write_output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate routing predictions after normalizing image and voice content."
    )
    parser.add_argument("--dataset", type=Path, default=default_dataset_path())
    parser.add_argument("--output", type=Path, default=Path("output.csv"))
    parser.add_argument("--trace-output", type=Path, default=None)
    parser.add_argument("--normalization-trace-output", type=Path, default=None)
    parser.add_argument(
        "--media-mode",
        choices=("off", "auto", "required"),
        default="auto",
        help=(
            "off: never call a provider; auto: use OpenAI when configured and otherwise fall back; "
            "required: fail if any media cannot be normalized"
        ),
    )
    parser.add_argument(
        "--media-cache",
        type=Path,
        default=Path(".cache/media_normalization.json"),
        help="Persistent cache for image descriptions and voice transcripts.",
    )
    parser.add_argument("--refresh-media-cache", action="store_true")
    return parser


def _provider_for_mode(mode: str):
    if mode == "off":
        return None
    if not os.getenv("OPENAI_API_KEY"):
        if mode == "required":
            raise MediaNormalizationError("OPENAI_API_KEY is required by --media-mode required")
        return None
    return OpenAIMediaProvider()


def _print_normalization_summary(results: list[NormalizationResult]) -> None:
    statuses = Counter(result.content.status for result in results)
    media = [result for result in results if result.content.media_type]
    successful = sum(result.content.status in {"normalized", "cached"} for result in media)
    print(f"Media normalized or cached: {successful}/{len(media)}")
    print(
        "Normalization statuses:",
        ", ".join(f"{key}={value}" for key, value in sorted(statuses.items())),
    )


def main() -> int:
    args = build_parser().parse_args()
    try:
        bundle = load_dataset(args.dataset)
        provider = _provider_for_mode(args.media_mode)
        cache = JsonMediaCache(args.media_cache)
        normalization_results = normalize_messages(
            bundle,
            bundle.messages,
            provider=provider,
            cache=cache,
            refresh_cache=args.refresh_media_cache,
            required=args.media_mode == "required",
        )
        normalized_messages = [result.message for result in normalization_results]
        routing_results = route_messages(bundle, normalized_messages)
        predictions = [result.prediction for result in routing_results]
        validate_predictions(
            predictions,
            expected_message_ids=[message.message_id for message in bundle.messages],
            valid_evidence_ids=set(bundle.history_by_id),
            bundle=bundle,
        )
        write_output(args.output, predictions)
        validate_output_file(args.output, bundle)
        if args.trace_output is not None:
            write_decision_traces(args.trace_output, [result.trace for result in routing_results])
        if args.normalization_trace_output is not None:
            write_normalization_traces(args.normalization_trace_output, normalization_results)
    except (DatasetError, OutputValidationError, MediaNormalizationError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print(f"Wrote {len(predictions)} predictions to {args.output.resolve()}")
    _print_normalization_summary(normalization_results)
    actions = Counter(prediction.action for prediction in predictions)
    types = Counter(prediction.message_type for prediction in predictions)
    print("Actions:", ", ".join(f"{key}={value}" for key, value in sorted(actions.items())))
    print("Top message types:", ", ".join(f"{key}={value}" for key, value in types.most_common(5)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
