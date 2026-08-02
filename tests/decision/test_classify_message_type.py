import sys
import os

# ensure code/ is importable
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
CODE_PATH = os.path.join(ROOT, "code")
if CODE_PATH not in sys.path:
    sys.path.insert(0, CODE_PATH)

from decision import rules_engine as rules


def test_event_with_numeric_leaving():
    text = "Bus is leaving 15 mins early because stadium road is blocked"
    assert rules.EVENT_RE.search(text)
    assert rules.classify_message_type(text, "group", False, False, 0) == "event"


def test_forward_detected():
    text = "Fwd as received. Drink warm water every hour and avoid cold food"
    assert rules.FORWARD_HINT_RE.search(text)
    assert rules.classify_message_type(text, "group", False, False, 11) == "forward"


def test_non_event_text():
    text = "This is unrelated chit-chat about weekend plans"
    mt = rules.classify_message_type(text, "group", False, False, 0)
    assert mt in ("personal", "unknown")
