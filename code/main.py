import os
import csv
import pandas as pd
from data_loader import DataLoader
from multimodal import MultimodalProcessor
from context_builder import ContextBuilder
from router import NotificationRouter

def main():
    print("[Main] Starting Message Notification Router pipeline...")
    
    # 1. Load Data
    dl = DataLoader(dataset_dir="dataset").load_all()
    
    # 2. Process Multimodal Media (OCR & Audio Transcription)
    mp = MultimodalProcessor()
    mp.process_all_media(dl)
    
    # 3. Context & Evidence Builder
    cb = ContextBuilder(dl, mp)
    
    # 4. Router Engine
    router = NotificationRouter()

    output_path = os.path.join("dataset", "output.csv")
    predictions = []

    total_msgs = len(dl.messages)
    print(f"[Main] Processing {total_msgs} messages for dataset/output.csv...")

    for idx, row in dl.messages.iterrows():
        msg_dict = row.to_dict()
        ctx = cb.build_context(msg_dict)
        pred = router.route(ctx)

        predictions.append({
            'message_id': str(row['message_id']),
            'action': pred['action'],
            'message_type': pred['message_type'],
            'reason': pred['reason'],
            'confidence': round(float(pred['confidence']), 2),
            'evidence_message_ids': pred['evidence_message_ids']
        })

    # Save to dataset/output.csv
    fieldnames = ['message_id', 'action', 'message_type', 'reason', 'confidence', 'evidence_message_ids']
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(predictions)

    print(f"[Main] [SUCCESS] Successfully generated {len(predictions)} predictions in {output_path}")

    # Summary Statistics
    out_df = pd.read_csv(output_path)
    print("\n--- Output Action Summary ---")
    print(out_df['action'].value_counts())

    print("\n--- Output Message Type Summary ---")
    print(out_df['message_type'].value_counts())

if __name__ == "__main__":
    main()
