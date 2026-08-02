#!/usr/bin/env python3
"""CLI entrypoint for the Message Notification Router.

Usage:
    python main.py --in dataset/messages.csv --out dataset/output.csv
    python main.py --rebuild-cache
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

import config  # noqa: E402
from data import loader  # noqa: E402
from media import cache as media_cache  # noqa: E402
from retrieval import evidence as evidence_mod  # noqa: E402
from decision import policy  # noqa: E402
from output import writer  # noqa: E402


def resolve_text(msg: dict, bundle, cache: dict, rebuild: bool) -> str:
    """Return the text to analyze for this message: message_text (a caption,
    for media messages) combined with OCR/ASR output for image/voice
    messages, since either alone can be empty/uninformative.
    """
    caption = msg.get("message_text", "") or ""
    media_type = (msg.get("media_type") or "").strip()
    if media_type in ("image", "voice"):
        media_id = msg.get("media_id") or ""
        file_path = bundle.get_media_path(media_type, media_id)
        media_text = media_cache.get_media_text(media_type, media_id, file_path, rebuild=rebuild, cache=cache)
        combined = " ".join(t for t in (caption, media_text) if t).strip()
        return combined
    return caption


def run(input_path: Path, output_path: Path, rebuild_cache: bool = False) -> int:
    bundle = loader.load_all_csvs()
    messages_df = loader.load_messages(input_path)
    if messages_df.empty:
        print(f"No messages found in {input_path}", file=sys.stderr)
        return 1

    cache = media_cache.load_cache()
    results = []
    for msg in messages_df.to_dict("records"):
        text_for_analysis = resolve_text(msg, bundle, cache, rebuild_cache)

        candidates = bundle.candidate_history_for_message(msg)
        evidence_ids = evidence_mod.find_evidence(text_for_analysis, candidates)

        decision = policy.decide(msg, text_for_analysis, bundle, evidence_ids)
        results.append({"message_id": msg.get("message_id", ""), **decision})

    media_cache.persist(cache)
    writer.write_output(results, output_path)

    print(f"Wrote {len(results)} predictions to {output_path}")
    _print_distribution(results)
    return 0


def _print_distribution(results) -> None:
    from collections import Counter

    actions = Counter(r["action"] for r in results)
    types = Counter(r["message_type"] for r in results)
    print("action distribution:", dict(actions))
    print("message_type distribution:", dict(types))


def main() -> int:
    parser = argparse.ArgumentParser(description="Route WhatsApp-style messages to notify/digest/mute.")
    parser.add_argument("--in", dest="input_path", default=str(config.DEFAULT_INPUT))
    parser.add_argument("--out", dest="output_path", default=str(config.DEFAULT_OUTPUT))
    parser.add_argument("--rebuild-cache", action="store_true", help="Recompute OCR/ASR instead of using .cache/")
    args = parser.parse_args()

    return run(Path(args.input_path), Path(args.output_path), rebuild_cache=args.rebuild_cache)


if __name__ == "__main__":
    raise SystemExit(main())
