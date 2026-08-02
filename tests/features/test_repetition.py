import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent.parent / "code"
sys.path.insert(0, str(CODE_DIR))

from features import repetition as rep  # noqa: E402


def test_find_near_duplicates_expected():
    history = [
        {"message_id": "m1", "message_text": "50% off on all shoes this weekend only!"},
        {"message_id": "m2", "message_text": "Your package has been delivered."},
    ]
    matches = rep.find_near_duplicates("50% off on all shoes this weekend!", history)
    assert matches
    assert matches[0][0]["message_id"] == "m1"


def test_find_near_duplicates_unrelated_edge():
    history = [{"message_id": "m1", "message_text": "Happy birthday!"}]
    matches = rep.find_near_duplicates("Meeting moved to 3pm tomorrow", history)
    assert matches == []


def test_find_near_duplicates_empty_input_failure():
    assert rep.find_near_duplicates("", [{"message_id": "m1", "message_text": "hi"}]) == []
    assert rep.find_near_duplicates("hi", []) == []
