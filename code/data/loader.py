"""Load all CSVs and build indexed lookup structures used by the rest of the
pipeline. Everything here is read-only, in-memory, and pandas-based.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


def _read_csv(path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str, keep_default_na=False)


@dataclass
class DataBundle:
    users: pd.DataFrame
    groups: pd.DataFrame
    group_members: pd.DataFrame
    business_accounts: pd.DataFrame
    user_business_history: pd.DataFrame
    message_history: pd.DataFrame
    message_events: pd.DataFrame
    images: pd.DataFrame
    voice_notes: pd.DataFrame
    daily_notification_summary: pd.DataFrame

    # indexed lookups, built in __post_init__
    users_by_id: Dict[str, dict] = field(default_factory=dict)
    groups_by_id: Dict[str, dict] = field(default_factory=dict)
    group_members_by_group: Dict[str, List[dict]] = field(default_factory=dict)
    group_member_by_group_user: Dict[tuple, dict] = field(default_factory=dict)
    business_by_id: Dict[str, dict] = field(default_factory=dict)
    user_business_by_pair: Dict[tuple, dict] = field(default_factory=dict)
    history_by_sender_user: Dict[str, List[dict]] = field(default_factory=dict)
    history_by_business: Dict[str, List[dict]] = field(default_factory=dict)
    history_by_group: Dict[str, List[dict]] = field(default_factory=dict)
    history_by_user: Dict[str, List[dict]] = field(default_factory=dict)
    history_by_id: Dict[str, dict] = field(default_factory=dict)
    events_by_message: Dict[str, List[dict]] = field(default_factory=dict)
    events_by_user_sender: Dict[tuple, List[dict]] = field(default_factory=dict)
    image_path_by_id: Dict[str, str] = field(default_factory=dict)
    voice_path_by_id: Dict[str, str] = field(default_factory=dict)
    daily_summary_by_user: Dict[str, List[dict]] = field(default_factory=dict)

    def __post_init__(self):
        self.users_by_id = _index_by(self.users, "user_id")
        self.groups_by_id = _index_by(self.groups, "group_id")
        self.business_by_id = _index_by(self.business_accounts, "business_id")
        self.image_path_by_id = _index_by(self.images, "image_id", value_key="file_path")
        self.voice_path_by_id = _index_by(self.voice_notes, "voice_note_id", value_key="file_path")

        for row in self.group_members.to_dict("records"):
            self.group_members_by_group.setdefault(row.get("group_id", ""), []).append(row)
            key = (row.get("group_id", ""), row.get("user_id", ""))
            self.group_member_by_group_user[key] = row

        for row in self.user_business_history.to_dict("records"):
            key = (row.get("user_id", ""), row.get("business_id", ""))
            self.user_business_by_pair[key] = row

        for row in self.message_history.to_dict("records"):
            mid = row.get("message_id", "")
            self.history_by_id[mid] = row
            if row.get("sender_user_id"):
                self.history_by_sender_user.setdefault(row["sender_user_id"], []).append(row)
            if row.get("business_id"):
                self.history_by_business.setdefault(row["business_id"], []).append(row)
            if row.get("group_id"):
                self.history_by_group.setdefault(row["group_id"], []).append(row)
            if row.get("user_id"):
                self.history_by_user.setdefault(row["user_id"], []).append(row)

        for row in self.message_events.to_dict("records"):
            self.events_by_message.setdefault(row.get("message_id", ""), []).append(row)
            key = (row.get("user_id", ""), row.get("message_id", ""))
            self.events_by_user_sender.setdefault(key, []).append(row)

        for row in self.daily_notification_summary.to_dict("records"):
            self.daily_summary_by_user.setdefault(row.get("user_id", ""), []).append(row)

    # --- convenience getters -------------------------------------------------
    def get_user(self, user_id: Optional[str]) -> dict:
        return self.users_by_id.get(user_id or "", {})

    def get_group(self, group_id: Optional[str]) -> dict:
        return self.groups_by_id.get(group_id or "", {})

    def get_group_member(self, group_id: Optional[str], user_id: Optional[str]) -> dict:
        return self.group_member_by_group_user.get((group_id or "", user_id or ""), {})

    def get_business(self, business_id: Optional[str]) -> dict:
        return self.business_by_id.get(business_id or "", {})

    def get_user_business_history(self, user_id: Optional[str], business_id: Optional[str]) -> dict:
        return self.user_business_by_pair.get((user_id or "", business_id or ""), {})

    def get_media_path(self, media_type: Optional[str], media_id: Optional[str]) -> Optional[str]:
        if not media_id:
            return None
        if media_type == "image":
            return self.image_path_by_id.get(media_id)
        if media_type == "voice":
            return self.voice_path_by_id.get(media_id)
        return None

    def get_events_for_message(self, message_id: Optional[str]) -> List[dict]:
        return self.events_by_message.get(message_id or "", [])

    def get_daily_summary(self, user_id: Optional[str], date_str: Optional[str]) -> dict:
        rows = self.daily_summary_by_user.get(user_id or "", [])
        if not date_str:
            return {}
        for row in rows:
            if row.get("date") == date_str:
                return row
        return {}

    def candidate_history_for_message(self, msg: dict) -> List[dict]:
        """History rows scoped to the same sender/business/group/user as `msg`."""
        candidates: List[dict] = []
        seen_ids = set()

        def _add_all(rows):
            for r in rows:
                mid = r.get("message_id")
                if mid and mid not in seen_ids:
                    seen_ids.add(mid)
                    candidates.append(r)

        if msg.get("sender_user_id"):
            _add_all(self.history_by_sender_user.get(msg["sender_user_id"], []))
        if msg.get("business_id"):
            _add_all(self.history_by_business.get(msg["business_id"], []))
        if msg.get("group_id"):
            _add_all(self.history_by_group.get(msg["group_id"], []))
        # Always include this user's own history as a fallback pool.
        _add_all(self.history_by_user.get(msg.get("user_id", ""), []))
        return candidates


def _index_by(df: pd.DataFrame, key_col: str, value_key: Optional[str] = None) -> Dict[str, object]:
    if df.empty or key_col not in df.columns:
        return {}
    records = df.to_dict("records")
    if value_key:
        return {r[key_col]: r.get(value_key) for r in records if r.get(key_col)}
    return {r[key_col]: r for r in records if r.get(key_col)}


def load_messages(path) -> pd.DataFrame:
    """Load the input messages file (messages.csv or sample_messages.csv)."""
    return _read_csv(path)


def load_all_csvs(dataset_dir: Optional[Path] = None) -> DataBundle:
    files = config.CSV_FILES
    if dataset_dir is not None:
        files = {k: Path(dataset_dir) / Path(v).name for k, v in files.items()}
    return DataBundle(
        users=_read_csv(files["users"]),
        groups=_read_csv(files["groups"]),
        group_members=_read_csv(files["group_members"]),
        business_accounts=_read_csv(files["business_accounts"]),
        user_business_history=_read_csv(files["user_business_history"]),
        message_history=_read_csv(files["message_history"]),
        message_events=_read_csv(files["message_events"]),
        images=_read_csv(files["images"]),
        voice_notes=_read_csv(files["voice_notes"]),
        daily_notification_summary=_read_csv(files["daily_notification_summary"]),
    )
