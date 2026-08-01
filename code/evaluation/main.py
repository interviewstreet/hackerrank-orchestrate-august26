from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List


def load_csv(path: Path) -> List[Dict[str, str]]:
	if not path.exists():
		raise FileNotFoundError(f"File not found: {path}")
	with path.open("r", encoding="utf-8", newline="") as f:
		reader = csv.DictReader(f)
		if reader.fieldnames is None:
			raise ValueError(f"CSV has no header: {path}")
		return list(reader)


def normalize(value: str) -> str:
	return (value or "").strip().lower()


def evaluate(pred_rows: List[Dict[str, str]], gold_rows: List[Dict[str, str]]) -> str:
	pred_by_id = {normalize(r.get("message_id", "")): r for r in pred_rows if normalize(r.get("message_id", ""))}
	gold_by_id = {normalize(r.get("message_id", "")): r for r in gold_rows if normalize(r.get("message_id", ""))}

	common_ids = sorted(set(pred_by_id).intersection(gold_by_id))
	if not common_ids:
		raise ValueError(
			"No overlapping message_id values between prediction and gold files. "
			"If evaluating against sample_messages.csv, generate predictions with "
			"`python3 code/main.py --input-file sample_messages.csv --output-file dataset/output_sample.csv`."
		)

	action_ok = 0
	type_ok = 0
	evidence_overlap_ok = 0
	confidence_mae = 0.0
	reason_non_empty = 0

	misses: List[str] = []

	for mid in common_ids:
		pred = pred_by_id[mid]
		gold = gold_by_id[mid]

		pred_action = normalize(pred.get("action", ""))
		gold_action = normalize(gold.get("action", ""))
		pred_type = normalize(pred.get("message_type", ""))
		gold_type = normalize(gold.get("message_type", ""))

		if pred_action == gold_action:
			action_ok += 1
		if pred_type == gold_type:
			type_ok += 1

		pred_reason = (pred.get("reason") or "").strip()
		if pred_reason:
			reason_non_empty += 1

		pred_ev = set((pred.get("evidence_message_ids") or "none").split(";"))
		gold_ev = set((gold.get("evidence_message_ids") or "none").split(";"))
		pred_ev = {x.strip() for x in pred_ev if x.strip()}
		gold_ev = {x.strip() for x in gold_ev if x.strip()}

		if ("none" in pred_ev and "none" in gold_ev) or (pred_ev.intersection(gold_ev)):
			evidence_overlap_ok += 1

		try:
			pred_conf = float(pred.get("confidence", "0") or 0)
			gold_conf = float(gold.get("confidence", "0") or 0)
			confidence_mae += abs(pred_conf - gold_conf)
		except ValueError:
			confidence_mae += 1.0

		if pred_action != gold_action or pred_type != gold_type:
			misses.append(
				f"{mid}: action={pred_action}/{gold_action}, type={pred_type}/{gold_type}"
			)

	total = len(common_ids)
	action_acc = action_ok / total
	type_acc = type_ok / total
	evidence_overlap = evidence_overlap_ok / total
	confidence_mae /= total
	reason_fill = reason_non_empty / total

	lines = [
		f"Compared rows: {total}",
		f"Action accuracy: {action_acc:.3f}",
		f"Message type accuracy: {type_acc:.3f}",
		f"Evidence overlap rate: {evidence_overlap:.3f}",
		f"Reason non-empty rate: {reason_fill:.3f}",
		f"Confidence MAE: {confidence_mae:.3f}",
	]

	if misses:
		lines.append("")
		lines.append("Top mismatches:")
		lines.extend(misses[:15])

	return "\n".join(lines)


def find_dataset_dir(cli_value: str | None) -> Path:
	if cli_value:
		path = Path(cli_value).expanduser().resolve()
		if not path.exists():
			raise FileNotFoundError(f"Dataset directory not found: {path}")
		return path
	cwd = Path.cwd().resolve()
	for candidate in [cwd / "dataset", cwd.parent / "dataset"]:
		if (candidate / "sample_messages.csv").exists():
			return candidate
	raise FileNotFoundError("Could not locate dataset directory. Use --dataset-dir.")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Evaluate predictions against dataset/sample_messages.csv")
	parser.add_argument("--dataset-dir", default=None, help="Path to dataset directory")
	parser.add_argument(
		"--pred-file",
		default=None,
		help="Path to prediction CSV. Defaults to <dataset-dir>/output.csv",
	)
	parser.add_argument(
		"--gold-file",
		default=None,
		help="Path to gold CSV. Defaults to <dataset-dir>/sample_messages.csv",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	dataset_dir = find_dataset_dir(args.dataset_dir)
	pred_file = Path(args.pred_file).expanduser().resolve() if args.pred_file else dataset_dir / "output.csv"
	gold_file = Path(args.gold_file).expanduser().resolve() if args.gold_file else dataset_dir / "sample_messages.csv"

	pred = load_csv(pred_file)
	gold = load_csv(gold_file)
	report = evaluate(pred, gold)
	print(report)


if __name__ == "__main__":
	main()
