import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent.parent / "code"
sys.path.insert(0, str(CODE_DIR))

from data import loader  # noqa: E402


def test_load_all_csvs_expected():
    bundle = loader.load_all_csvs()
    assert not bundle.users.empty
    assert "u_001" in bundle.users_by_id


def test_load_all_csvs_missing_key_lookup_edge():
    bundle = loader.load_all_csvs()
    # Looking up a user/business/group that doesn't exist should return {}
    # rather than raising.
    assert bundle.get_user("nonexistent_user") == {}
    assert bundle.get_business("nonexistent_biz") == {}
    assert bundle.get_group("nonexistent_group") == {}


def test_load_all_csvs_missing_file_failure(tmp_path):
    bundle = loader.load_all_csvs(dataset_dir=tmp_path)
    # No CSVs at this empty dir -> everything loads as empty DataFrames, no crash.
    assert bundle.users.empty
    assert bundle.get_user("u_001") == {}
