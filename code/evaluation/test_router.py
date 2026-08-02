from __future__ import annotations

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


def _load_main_module():
	repo_root = Path(__file__).resolve().parents[2]
	module_path = repo_root / "code" / "main.py"
	spec = importlib.util.spec_from_file_location("router_main", module_path)
	if spec is None or spec.loader is None:
		raise RuntimeError("Could not load router main module")
	module = importlib.util.module_from_spec(spec)
	sys.modules[spec.name] = module
	spec.loader.exec_module(module)
	return module


router_main = _load_main_module()
ALLOWED_ACTIONS = router_main.ALLOWED_ACTIONS
ALLOWED_MESSAGE_TYPES = router_main.ALLOWED_MESSAGE_TYPES
OUTPUT_COLUMNS = router_main.OUTPUT_COLUMNS
Router = router_main.Router
write_output = router_main.write_output


class RouterContractTests(unittest.TestCase):
	def setUp(self) -> None:
		self.repo_root = Path(__file__).resolve().parents[2]
		self.dataset_dir = self.repo_root / "dataset"

	def _load_rows(self, path: Path) -> list[dict[str, str]]:
		with path.open("r", encoding="utf-8", newline="") as f:
			return list(csv.DictReader(f))

	def test_sample_input_predictions_are_contract_compliant(self) -> None:
		router = Router(self.dataset_dir, input_file="sample_messages.csv")
		predictions = router.predict()

		self.assertEqual(len(predictions), 30)
		for row in predictions:
			self.assertIn(row["action"], ALLOWED_ACTIONS)
			self.assertIn(row["message_type"], ALLOWED_MESSAGE_TYPES)
			self.assertTrue(row["reason"].strip())
			self.assertGreaterEqual(float(row["confidence"]), 0.0)
			self.assertLessEqual(float(row["confidence"]), 1.0)

	def test_output_writer_has_exact_required_columns(self) -> None:
		router = Router(self.dataset_dir, input_file="messages.csv")
		predictions = router.predict()

		with tempfile.TemporaryDirectory() as temp_dir:
			out_path = Path(temp_dir) / "out.csv"
			write_output(out_path, predictions)
			rows = self._load_rows(out_path)
			self.assertGreater(len(rows), 0)
			self.assertEqual(list(rows[0].keys()), OUTPUT_COLUMNS)

	def test_predictions_cover_all_message_ids_exactly_once(self) -> None:
		router = Router(self.dataset_dir, input_file="messages.csv")
		predictions = router.predict()

		with (self.dataset_dir / "messages.csv").open("r", encoding="utf-8", newline="") as f:
			message_rows = list(csv.DictReader(f))

		input_ids = [row["message_id"].strip() for row in message_rows if row.get("message_id", "").strip()]
		pred_ids = [row["message_id"].strip() for row in predictions if row.get("message_id", "").strip()]

		self.assertEqual(len(input_ids), len(pred_ids))
		self.assertEqual(len(set(pred_ids)), len(pred_ids))
		self.assertEqual(set(input_ids), set(pred_ids))

	def test_predictions_are_deterministic_for_same_input(self) -> None:
		router_a = Router(self.dataset_dir, input_file="sample_messages.csv")
		router_b = Router(self.dataset_dir, input_file="sample_messages.csv")
		predictions_a = router_a.predict()
		predictions_b = router_b.predict()

		self.assertEqual(predictions_a, predictions_b)

	def test_evidence_field_is_non_empty_and_bounded(self) -> None:
		router = Router(self.dataset_dir, input_file="sample_messages.csv")
		predictions = router.predict()

		for row in predictions:
			evidence = (row.get("evidence_message_ids") or "").strip()
			self.assertTrue(evidence)
			if evidence != "none":
				parts = [p.strip() for p in evidence.split(";") if p.strip()]
				self.assertGreaterEqual(len(parts), 1)
				self.assertLessEqual(len(parts), 3)


if __name__ == "__main__":
	unittest.main()