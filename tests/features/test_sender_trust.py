import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent.parent / "code"
sys.path.insert(0, str(CODE_DIR))

from features import sender_trust as st  # noqa: E402


def test_business_trust_expected():
    row = {
        "official_domain": "amazon.in",
        "domain_used_by_sender": "amazon.in",
        "account_age_days": "900",
        "domain_used_by_sender_age_days": "900",
        "verified": "1",
        "user_reports_30d": "0",
    }
    result = st.business_trust(row)
    assert result["verified"] is True
    assert result["domain_mismatch"] is False
    assert result["high_reports"] is False


def test_business_trust_domain_mismatch_edge():
    row = {
        "official_domain": "amazon.in",
        "domain_used_by_sender": "amaz0n-support.co",
        "domain_used_by_sender_age_days": "5",
        "verified": "0",
        "user_reports_30d": "4",
    }
    result = st.business_trust(row)
    assert result["domain_mismatch"] is True
    assert result["is_new_domain"] is True
    assert result["high_reports"] is True


def test_business_trust_missing_row_failure():
    result = st.business_trust({})
    assert result["has_business"] is False
    assert result["verified"] is False
