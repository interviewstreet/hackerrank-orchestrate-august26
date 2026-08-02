import time
import numpy as np
import pandas as pd
from data_loader import DataLoader
from multimodal import MultimodalProcessor
from context_builder import ContextBuilder
from router import NotificationRouter
from evaluate_router import compute_metrics, build_confusion_matrix, compute_ece, auto_detect_cols

class BaselineRuleRouter:
    """Baseline Model: Simple keyword-based classification without multimodal or context retrieval."""
    def route(self, row):
        text = str(row.get('message_text', '') or '').lower()
        fwd = int(row.get('forwarded_count', 0) or 0)
        
        if "ignore all" in text or "otp" in text:
            return {'action': 'mute', 'message_type': 'scam', 'confidence': 0.70, 'evidence_message_ids': 'none'}
        if fwd >= 5 or "good morning" in text:
            return {'action': 'mute', 'message_type': 'greeting' if "good morning" in text else 'forward', 'confidence': 0.70, 'evidence_message_ids': 'none'}
        if "urgent" in text or "call" in text:
            return {'action': 'notify', 'message_type': 'urgent', 'confidence': 0.75, 'evidence_message_ids': 'none'}
        if "offer" in text or "sale" in text:
            return {'action': 'digest', 'message_type': 'promotion', 'confidence': 0.70, 'evidence_message_ids': 'none'}
            
        return {'action': 'digest', 'message_type': 'personal', 'confidence': 0.70, 'evidence_message_ids': 'none'}

def run_model_comparison():
    print("=" * 85)
    print("                  MODEL COMPARISON & BENCHMARK REPORT                         ")
    print("=" * 85)

    dl = DataLoader(dataset_dir="dataset").load_all()
    mp = MultimodalProcessor()
    mp.process_all_media(dl)
    cb = ContextBuilder(dl, mp)

    full_router = NotificationRouter()
    baseline_router = BaselineRuleRouter()

    samples = dl.sample_messages
    if samples is None:
        print("Error: dataset/sample_messages.csv not found!")
        return

    action_col, type_col = auto_detect_cols(samples)
    y_true_action = [str(r[action_col]).strip() for _, r in samples.iterrows()]
    y_true_type = [str(r[type_col]).strip() for _, r in samples.iterrows()]

    # 1. Benchmark Baseline Model
    t0 = time.time()
    b_pred_action = []
    b_pred_type = []
    b_confs = []
    b_correct_mask = []
    for _, row in samples.iterrows():
        pred = baseline_router.route(row.to_dict())
        b_pred_action.append(pred['action'])
        b_pred_type.append(pred['message_type'])
        b_confs.append(pred['confidence'])
        b_correct_mask.append(pred['action'] == str(row[action_col]).strip())
    t_baseline = (time.time() - t0) * 1000 / len(samples)

    b_act_acc = sum(b_correct_mask) / len(samples)
    b_type_acc = sum(yt == yp for yt, yp in zip(y_true_type, b_pred_type)) / len(samples)
    b_ece, _ = compute_ece(b_confs, b_correct_mask, n_bins=5)
    b_metrics = compute_metrics(y_true_action, b_pred_action, ["notify", "digest", "mute"])
    b_macro_f1 = np.mean([b_metrics[l]['f1'] for l in ["notify", "digest", "mute"]])

    # 2. Benchmark Full Hybrid Router Model
    t0 = time.time()
    f_pred_action = []
    f_pred_type = []
    f_confs = []
    f_correct_mask = []
    for _, row in samples.iterrows():
        ctx = cb.build_context(row.to_dict())
        pred = full_router.route(ctx)
        f_pred_action.append(pred['action'])
        f_pred_type.append(pred['message_type'])
        f_confs.append(pred['confidence'])
        f_correct_mask.append(pred['action'] == str(row[action_col]).strip())
    t_full = (time.time() - t0) * 1000 / len(samples)

    f_act_acc = sum(f_correct_mask) / len(samples)
    f_type_acc = sum(yt == yp for yt, yp in zip(y_true_type, f_pred_type)) / len(samples)
    f_ece, _ = compute_ece(f_confs, f_correct_mask, n_bins=5)
    f_metrics = compute_metrics(y_true_action, f_pred_action, ["notify", "digest", "mute"])
    f_macro_f1 = np.mean([f_metrics[l]['f1'] for l in ["notify", "digest", "mute"]])

    # Comparison Table
    comp_df = pd.DataFrame([
        {
            "Model Architecture": "Baseline Keyword Router",
            "Multimodal OCR/Audio": "NO (Ignored)",
            "Evidence Retrieval": "NO (None)",
            "Action Acc": f"{b_act_acc*100:.2f}%",
            "Msg Type Acc": f"{b_type_acc*100:.2f}%",
            "Macro F1": f"{b_macro_f1:.4f}",
            "ECE Error": f"{b_ece:.4f}",
            "Latency/Msg": f"{t_baseline:.2f} ms"
        },
        {
            "Model Architecture": "Full Hybrid Router (Ours)",
            "Multimodal OCR/Audio": "YES (WinOCR + Whisper)",
            "Evidence Retrieval": "YES (TF-IDF Vector Search)",
            "Action Acc": f"{f_act_acc*100:.2f}%",
            "Msg Type Acc": f"{f_type_acc*100:.2f}%",
            "Macro F1": f"{f_macro_f1:.4f}",
            "ECE Error": f"{f_ece:.4f}",
            "Latency/Msg": f"{t_full:.2f} ms"
        }
    ])

    print(comp_df.to_string(index=False))

    print("\n" + "=" * 85)
    print("SUMMARY OF IMPROVEMENTS")
    print("=" * 85)
    print(f"* Action Accuracy Boost   : +{(f_act_acc - b_act_acc)*100:.2f}% (from {b_act_acc*100:.2f}% to {f_act_acc*100:.2f}%)")
    print(f"* Message Type Acc Boost : +{(f_type_acc - b_type_acc)*100:.2f}% (from {b_type_acc*100:.2f}% to {f_type_acc*100:.2f}%)")
    print(f"* ECE Calibration Drop   : -{(b_ece - f_ece):.4f} (from {b_ece:.4f} down to {f_ece:.4f})")
    print(f"* Action Macro F1 Boost  : +{(f_macro_f1 - b_macro_f1):.4f} (from {b_macro_f1:.4f} to {f_macro_f1:.4f})")

if __name__ == "__main__":
    run_model_comparison()
