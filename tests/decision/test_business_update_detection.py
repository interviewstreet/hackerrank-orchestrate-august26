import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
CODE_PATH = os.path.join(ROOT, "code")
if CODE_PATH not in sys.path:
    sys.path.insert(0, CODE_PATH)

from decision import rules_engine as rules


def test_feedback_business_update():
    text = (
        "We would love to hear about your experience. Please click the link to give your valuable feedback."
    )
    assert rules.BUSINESS_UPDATE_RE.search(text)
    assert rules.classify_message_type(text, "business", False, False, 0) == "business_update"


def test_safety_advisory_business_update():
    text = "Safety advisory image attached. We never ask for OTP or payment details on calls."
    assert rules.BUSINESS_UPDATE_RE.search(text)
    assert rules.classify_message_type(text, "business", False, False, 0) == "business_update"


def test_promo_still_promotion():
    text = "Huge sale! 50% off today only. Shop now!"
    assert rules.classify_message_type(text, "business", False, False, 0) == "promotion"
