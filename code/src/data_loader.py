from pathlib import Path
import pandas as pd


class DataLoader:

    def __init__(self, dataset_dir=None):
        if dataset_dir is None:
            dataset_dir = Path(__file__).resolve().parents[2] / "dataset"

        self.dataset_dir = Path(dataset_dir)

    def load_csv(self, file_name):
        file_path = self.dataset_dir / file_name

        if not file_path.exists():
            print(f"[WARNING] File not found: {file_path}")
            return pd.DataFrame()

        try:
            df = pd.read_csv(file_path)
            print(f"[LOADED] {file_name}: {len(df)} rows")
            return df
        except Exception as e:
            print(f"[ERROR] Failed to load {file_name}: {e}")
            return pd.DataFrame()

    def load_all(self):

        file_names = [
            "messages.csv",
            "sample_messages.csv",
            "users.csv",
            "groups.csv",
            "group_members.csv",
            "business_accounts.csv",
            "user_business_history.csv",
            "message_history.csv",
            "message_events.csv",
            "images.csv",
            "voice_notes.csv",
            "daily_notification_summary.csv"
        ]

        data = {}

        for file_name in file_names:
            key = file_name.replace(".csv", "")
            data[key] = self.load_csv(file_name)

        return data