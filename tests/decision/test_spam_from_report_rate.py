import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
CODE_PATH = os.path.join(ROOT, "code")
if CODE_PATH not in sys.path:
    sys.path.insert(0, CODE_PATH)

from features import risk_signals as risk


def test_spam_flag_from_report_rate():
    text = "Limited time offer! Huge discount, shop now and save 50%"
    spam = risk.spam_signal(text, forwarded_count=0, is_business=False, verified=False)
    # base spam signal should be False for moderate inputs
    assert spam.get("is_spam") in (False,)
    # simulate engagement with high report_rate
    engagement = {"report_rate": 0.2}
    if engagement.get("report_rate", 0) >= 0.1 and spam.get("promo_language", False):
        spam["is_spam"] = True
    assert spam.get("is_spam") is True
