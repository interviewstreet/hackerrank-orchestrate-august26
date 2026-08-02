import os
import sys
import numpy as np
import pandas as pd
from data_loader import DataLoader
from multimodal import MultimodalProcessor
from context_builder import ContextBuilder
from router import NotificationRouter

def auto_detect_cols(df):
    action_col = "expected_action" if "expected_action" in df.columns else "action"
    type_col = "expected_message_type" if "expected_message_type" in df.columns else "message_type"
    return action_col, type_col

def compute_metrics(y_true, y_pred, labels):
    metrics = {}
    for label in labels:
        tp = sum((yt == label and yp == label) for yt, yp in zip(y_true, y_pred))
        fp = sum((yt != label and yp == label) for yt, yp in zip(y_true, y_pred))
        fn = sum((yt == label and yp != label) for yt, yp in zip(y_true, y_pred))
        
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        
        metrics[label] = {"precision": prec, "recall": rec, "f1": f1, "count": sum(yt == label for yt in y_true)}
    return metrics

def build_confusion_matrix(y_true, y_pred, labels):
    matrix = pd.DataFrame(0, index=labels, columns=labels)
    for yt, yp in zip(y_true, y_pred):
        if yt in labels and yp in labels:
            matrix.loc[yt, yp] += 1
    return matrix

def compute_ece(confidences, correct_mask, n_bins=5):
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    total_samples = len(confidences)
    bin_reports = []

    for i in range(n_bins):
        bin_lower = bins[i]
        bin_upper = bins[i+1]
        
        # Select items in bin
        if i == n_bins - 1:
            in_bin = [(c >= bin_lower and c <= bin_upper) for c in confidences]
        else:
            in_bin = [(c >= bin_lower and c < bin_upper) for c in confidences]
            
        bin_confs = [c for c, m in zip(confidences, in_bin) if m]
        bin_correct = [cor for cor, m in zip(correct_mask, in_bin) if m]
        
        bin_size = len(bin_confs)
        if bin_size > 0:
            avg_conf = np.mean(bin_confs)
            avg_acc = np.mean(bin_correct)
            bin_weight = bin_size / total_samples
            ece += bin_weight * abs(avg_acc - avg_conf)
            bin_reports.append({
                "bin_range": f"[{bin_lower:.2f}, {bin_upper:.2f})",
                "count": bin_size,
                "avg_confidence": avg_conf,
                "actual_accuracy": avg_acc,
                "diff": abs(avg_acc - avg_conf)
            })
        else:
            bin_reports.append({
                "bin_range": f"[{bin_lower:.2f}, {bin_upper:.2f})",
                "count": 0,
                "avg_confidence": 0.0,
                "actual_accuracy": 0.0,
                "diff": 0.0
            })
            
    return ece, bin_reports

def run_evaluation():
    dl = DataLoader(dataset_dir="dataset").load_all()
    mp = MultimodalProcessor()
    mp.process_all_media(dl)
    cb = ContextBuilder(dl, mp)
    router = NotificationRouter()

    samples = dl.sample_messages
    if samples is None:
        print("Error: dataset/sample_messages.csv not found!")
        return

    action_col, type_col = auto_detect_cols(samples)

    y_true_action = []
    y_pred_action = []
    y_true_type = []
    y_pred_type = []
    confidences = []
    correct_action_mask = []
    miss_report = []

    for _, row in samples.iterrows():
        msg_dict = row.to_dict()
        ctx = cb.build_context(msg_dict)
        pred = router.route(ctx)

        truth_act = str(row[action_col]).strip()
        truth_typ = str(row[type_col]).strip()
        pred_act = str(pred['action']).strip()
        pred_typ = str(pred['message_type']).strip()
        conf = float(pred['confidence'])

        y_true_action.append(truth_act)
        y_pred_action.append(pred_act)
        y_true_type.append(truth_typ)
        y_pred_type.append(pred_typ)
        confidences.append(conf)

        is_act_correct = (truth_act == pred_act)
        correct_action_mask.append(is_act_correct)

        if not is_act_correct:
            miss_report.append({
                "message_id": row['message_id'],
                "truth_action": truth_act,
                "predicted_action": pred_act,
                "truth_type": truth_typ,
                "predicted_type": pred_typ,
                "confidence": conf,
                "reason": pred['reason']
            })

    total_samples = len(samples)
    action_acc = sum(correct_action_mask) / total_samples
    type_acc = sum(yt == yp for yt, yp in zip(y_true_type, y_pred_type)) / total_samples

    print("=" * 80)
    print("                      NOTIFICATION ROUTER EVALUATION REPORT                   ")
    print("=" * 80)
    print(f"Total Labeled Samples : {total_samples}")
    print(f"Action Accuracy      : {action_acc * 100:.2f}% ({sum(correct_action_mask)}/{total_samples})")
    print(f"Message Type Accuracy: {type_acc * 100:.2f}% ({sum(yt == yp for yt, yp in zip(y_true_type, y_pred_type))}/{total_samples})")
    print("-" * 80)

    # 1. Action Confusion Matrix & Metrics
    action_labels = ["notify", "digest", "mute"]
    act_cm = build_confusion_matrix(y_true_action, y_pred_action, action_labels)
    act_metrics = compute_metrics(y_true_action, y_pred_action, action_labels)

    print("\n--- ACTION CONFUSION MATRIX --- (Rows = Truth, Cols = Prediction)")
    print(act_cm.to_string())

    print("\n--- ACTION PER-CLASS METRICS ---")
    print(f"{'Class':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
    for lbl in action_labels:
        m = act_metrics[lbl]
        print(f"{lbl:<10} {m['precision']:<10.4f} {m['recall']:<10.4f} {m['f1']:<10.4f} {m['count']:<10}")

    # 2. Message Type Confusion Matrix & Metrics
    all_types = sorted(list(set(y_true_type + y_pred_type)))
    type_cm = build_confusion_matrix(y_true_type, y_pred_type, all_types)
    type_metrics = compute_metrics(y_true_type, y_pred_type, all_types)

    print("\n--- MESSAGE TYPE CONFUSION MATRIX --- (Rows = Truth, Cols = Prediction)")
    print(type_cm.to_string())

    print("\n--- MESSAGE TYPE PER-CLASS METRICS ---")
    print(f"{'Class':<16} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
    for lbl in all_types:
        m = type_metrics[lbl]
        print(f"{lbl:<16} {m['precision']:<10.4f} {m['recall']:<10.4f} {m['f1']:<10.4f} {m['count']:<10}")

    # 3. Calibration Report & ECE
    ece, bin_reports = compute_ece(confidences, correct_action_mask, n_bins=5)
    print("\n--- CALIBRATION REPORT & ECE ---")
    print(f"Expected Calibration Error (ECE): {ece:.4f}")
    print(f"{'Bin Range':<15} {'Count':<8} {'Avg Confidence':<16} {'Actual Accuracy':<16} {'Diff':<10}")
    for b in bin_reports:
        print(f"{b['bin_range']:<15} {b['count']:<8} {b['avg_confidence']:<16.4f} {b['actual_accuracy']:<16.4f} {b['diff']:<10.4f}")

    # 4. Miss Report
    print("\n--- MISS REPORT (Action Mismatches) ---")
    if not miss_report:
        print("No action misses! 100% Action Accuracy on sample ground truth.")
    else:
        for idx, m in enumerate(miss_report, 1):
            print(f"[{idx}] ID: {m['message_id']}")
            print(f"    Truth Action: {m['truth_action']} (Type: {m['truth_type']})")
            print(f"    Pred Action : {m['predicted_action']} (Type: {m['predicted_type']})")
            print(f"    Confidence  : {m['confidence']:.2f}")
            print(f"    Reason      : {m['reason']}")
            print("-" * 60)

if __name__ == "__main__":
    run_evaluation()
