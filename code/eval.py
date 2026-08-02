import os
import sys
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(__file__))
from context_builder import ContextBuilder
from media_processor import MediaProcessor
from router import Router

def evaluate_sample_messages(dataset_dir="dataset"):
    sample_path = os.path.join(dataset_dir, "sample_messages.csv")
    if not os.path.exists(sample_path):
        print(f"Sample messages file not found at {sample_path}")
        return

    sample_df = pd.read_csv(sample_path)
    cb = ContextBuilder(dataset_dir)
    mp = MediaProcessor(dataset_dir)
    router = Router(cb)

    total = len(sample_df)
    action_correct = 0
    type_correct = 0
    confidence_diffs = []
    evidence_matches = 0

    print(f"=== Evaluating Router on {total} Ground Truth Samples in sample_messages.csv ===")

    for idx, row in sample_df.iterrows():
        mid = row["message_id"]
        gt_action = str(row["action"]).strip().lower()
        gt_type = str(row["message_type"]).strip().lower()
        gt_conf = float(row["confidence"]) if pd.notna(row["confidence"]) else 0.8
        gt_ev = str(row["evidence_message_ids"]).strip()

        media_text = mp.process_message_media(row.get("media_type"), row.get("media_id"))
        pred = router.route_message(row, media_text)

        p_action = str(pred["action"]).strip().lower()
        p_type = str(pred["message_type"]).strip().lower()
        p_conf = float(pred["confidence"])
        p_ev = str(pred["evidence_message_ids"]).strip()

        is_act_ok = (p_action == gt_action)
        is_type_ok = (p_type == gt_type)

        if is_act_ok:
            action_correct += 1
        if is_type_ok:
            type_correct += 1

        confidence_diffs.append(abs(p_conf - gt_conf))

        if p_ev == gt_ev:
            evidence_matches += 1

        status_str = "OK" if is_act_ok and is_type_ok else "DIFF"
        print(f"[{status_str}] {mid} | GT Action: {gt_action} -> Pred: {p_action} | GT Type: {gt_type} -> Pred: {p_type}")

    action_acc = (action_correct / total) * 100
    type_acc = (type_correct / total) * 100
    mae_conf = float(np.mean(confidence_diffs))
    ev_acc = (evidence_matches / total) * 100

    print("\n" + "="*50)
    print("EVALUATION RESULTS SUMMARY:")
    print(f"Action Accuracy: {action_correct}/{total} ({action_acc:.2f}%)")
    print(f"Message Type Accuracy: {type_correct}/{total} ({type_acc:.2f}%)")
    print(f"Confidence MAE: {mae_conf:.4f}")
    print(f"Evidence Match Rate: {evidence_matches}/{total} ({ev_acc:.2f}%)")
    print("="*50 + "\n")

    return {
        "action_accuracy": action_acc,
        "type_accuracy": type_acc,
        "confidence_mae": mae_conf,
        "evidence_accuracy": ev_acc
    }

if __name__ == "__main__":
    evaluate_sample_messages()
