import os
import sys
import pandas as pd

sys.path.append(os.path.dirname(__file__))
from context_builder import ContextBuilder
from media_processor import MediaProcessor
from router import Router

def run_pipeline(dataset_dir="dataset", output_filename="output.csv"):
    messages_path = os.path.join(dataset_dir, "messages.csv")
    output_path = os.path.join(dataset_dir, output_filename)

    if not os.path.exists(messages_path):
        print(f"Error: {messages_path} not found!")
        return

    print(f"Loading input messages from {messages_path}...")
    messages_df = pd.read_csv(messages_path)

    cb = ContextBuilder(dataset_dir)
    mp = MediaProcessor(dataset_dir)
    router = Router(cb)

    results = []
    total_messages = len(messages_df)
    print(f"Routing {total_messages} messages...")

    for idx, row in messages_df.iterrows():
        mid = row["message_id"]
        media_text = mp.process_message_media(row.get("media_type"), row.get("media_id"))
        pred = router.route_message(row, media_text)

        results.append({
            "message_id": mid,
            "action": pred["action"],
            "message_type": pred["message_type"],
            "reason": pred["reason"],
            "confidence": round(float(pred["confidence"]), 4),
            "evidence_message_ids": pred["evidence_message_ids"]
        })

    output_df = pd.DataFrame(results)
    
    # Enforce exact column order
    columns_order = ["message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids"]
    output_df = output_df[columns_order]

    # Write output CSV
    output_df.to_csv(output_path, index=False)
    print(f"Successfully generated {output_path} with {len(output_df)} prediction rows.")

    # Display action breakdown
    action_counts = output_df["action"].value_counts().to_dict()
    type_counts = output_df["message_type"].value_counts().to_dict()
    print("\nRouting Summary:")
    print("Actions:", action_counts)
    print("Message Types:", type_counts)

if __name__ == "__main__":
    run_pipeline()
