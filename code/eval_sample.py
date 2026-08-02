import sys
import pandas as pd
from data_loader import DataLoader
from multimodal import MultimodalProcessor
from context_builder import ContextBuilder
from router import NotificationRouter

def evaluate_samples():
    dl = DataLoader(dataset_dir="dataset").load_all()
    mp = MultimodalProcessor()
    mp.process_all_media(dl)
    cb = ContextBuilder(dl, mp)
    router = NotificationRouter()

    samples = dl.sample_messages
    if samples is None:
        print("No sample_messages.csv found!")
        return

    correct_action = 0
    correct_type = 0
    total = len(samples)

    print(f"\n--- EVALUATING ON {total} SAMPLE MESSAGES ---")
    for _, row in samples.iterrows():
        msg_dict = row.to_dict()
        ctx = cb.build_context(msg_dict)
        pred = router.route(ctx)

        action_match = pred['action'] == row['action']
        type_match = pred['message_type'] == row['message_type']

        if action_match:
            correct_action += 1
        if type_match:
            correct_type += 1

        status = "[PASS]" if (action_match and type_match) else "[MISMATCH]"
        print(f"{status} ID: {row['message_id']}")
        print(f"   GT:   action={row['action']:<7} | type={row['message_type']:<15} | conf={row['confidence']}")
        print(f"   PRED: action={pred['action']:<7} | type={pred['message_type']:<15} | conf={pred['confidence']}")
        print(f"   EVIDENCE: PRED={pred['evidence_message_ids']} vs GT={row['evidence_message_ids']}")

    print(f"\nSummary:")
    print(f"Action Accuracy: {correct_action}/{total} ({correct_action/total*100:.1f}%)")
    print(f"Message Type Accuracy: {correct_type}/{total} ({correct_type/total*100:.1f}%)")

if __name__ == "__main__":
    evaluate_samples()
