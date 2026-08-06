from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[2] / "dataset"


@dataclass(frozen=True)
class DatasetContext:
    users: pd.DataFrame
    groups: pd.DataFrame
    group_members: pd.DataFrame
    business_accounts: pd.DataFrame
    user_business_history: pd.DataFrame
    message_history: pd.DataFrame
    message_events: pd.DataFrame
    daily_notification_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    images: pd.DataFrame = field(default_factory=pd.DataFrame)
    voice_notes: pd.DataFrame = field(default_factory=pd.DataFrame)
    data_dir: Path = DATA_DIR


@lru_cache(maxsize=1)
def get_context(data_dir: Path = DATA_DIR) -> DatasetContext:
    history = pd.read_csv(data_dir / "message_history.csv")
    history = history.copy()
    history["created_at"] = pd.to_datetime(history["created_at"], errors="coerce")
    daily_summary = pd.read_csv(data_dir / "daily_notification_summary.csv")
    daily_summary = daily_summary.copy()
    daily_summary["date"] = pd.to_datetime(daily_summary["date"], errors="coerce")

    return DatasetContext(
        users=pd.read_csv(data_dir / "users.csv"),
        groups=pd.read_csv(data_dir / "groups.csv"),
        group_members=pd.read_csv(data_dir / "group_members.csv"),
        business_accounts=pd.read_csv(data_dir / "business_accounts.csv"),
        user_business_history=pd.read_csv(data_dir / "user_business_history.csv"),
        message_history=history,
        message_events=pd.read_csv(data_dir / "message_events.csv"),
        daily_notification_summary=daily_summary,
        images=pd.read_csv(data_dir / "images.csv"),
        voice_notes=pd.read_csv(data_dir / "voice_notes.csv"),
        data_dir=data_dir,
    )
