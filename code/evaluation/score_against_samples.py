#!/usr/bin/env python3
"""Dev-only sanity check: run the pipeline on sample_messages.csv's inputs
and compare predicted action/message_type against the given labels. Prints
accuracy and a list of mismatches for manual review. Never used to tune
against hidden ground truth -- sample_messages.csv is participant-visible
style reference data.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from data import loader  # noqa: E402
from media import cache as media_cache  # noqa: E402
from retrieval import evidence as evidence_mod  # noqa: E402
from decision import policy  # noqa: E402
import main as pipeline_main  # noqa: E402


def run(sample_path=None) -> None:
    sample_path = Path(sample_path or config.SAMPLE_MESSAGES)
    bundle = loader.load_all_csvs()
    df = loader.load_messages(sample_path)
    if df.empty:
        print(f"No rows found in {sample_path}")
        return

    cache = media_cache.load_cache()
    total = len(df)
    action_correct = 0
    type_correct = 0
    mismatches = []

    for msg in df.to_dict("records"):
        text = pipeline_main.resolve_text(msg, bundle, cache, rebuild=False)
        candidates = bundle.candidate_history_for_message(msg)
        evidence_ids = evidence_mod.find_evidence(text, candidates)
        pred = policy.decide(msg, text, bundle, evidence_ids)

        gold_action = msg.get("action", "")
        gold_type = msg.get("message_type", "")

        a_ok = pred["action"] == gold_action
        t_ok = pred["message_type"] == gold_type
        action_correct += int(a_ok)
        type_correct += int(t_ok)

        if not (a_ok and t_ok):
            mismatches.append(
                {
                    "message_id": msg.get("message_id"),
                    "text": (msg.get("message_text") or "")[:80],
                    "gold": (gold_action, gold_type),
                    "pred": (pred["action"], pred["message_type"]),
                    "reason": pred["reason"],
                }
            )

    media_cache.persist(cache)

    print(f"n={total}")
    print(f"action accuracy: {action_correct}/{total} = {action_correct/total:.2%}")
    print(f"message_type accuracy: {type_correct}/{total} = {type_correct/total:.2%}")
    print(f"\nmismatches ({len(mismatches)}):")
    for m in mismatches:
        print(f"- {m['message_id']}: gold={m['gold']} pred={m['pred']}  text={m['text']!r}")
        print(f"    reason given: {m['reason']}")


if __name__ == "__main__":
    run()
