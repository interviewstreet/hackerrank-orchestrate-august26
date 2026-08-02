import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent.parent / "code"
sys.path.insert(0, str(CODE_DIR))

from retrieval import evidence  # noqa: E402


def test_find_evidence_known_similar_pair_expected():
    candidates = [
        {"message_id": "m1", "message_text": "Your order has been shipped and will arrive tomorrow"},
        {"message_id": "m2", "message_text": "Happy birthday, hope you have a great day"},
    ]
    ids = evidence.find_evidence("Your order has shipped and arrives tomorrow", candidates, threshold=0.1)
    assert "m1" in ids


def test_find_evidence_unrelated_pair_returns_none_edge():
    candidates = [{"message_id": "m1", "message_text": "Happy birthday to you"}]
    ids = evidence.find_evidence("Quarterly tax filing deadline reminder", candidates)
    assert ids == []


def test_find_evidence_empty_inputs_failure():
    assert evidence.find_evidence("", [{"message_id": "m1", "message_text": "hi"}]) == []
    assert evidence.find_evidence("hi", []) == []
