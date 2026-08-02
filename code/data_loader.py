import pandas as pd
import os

class DataLoader:
    def __init__(self, dataset_dir="dataset"):
        self.dataset_dir = dataset_dir
        self.messages = None
        self.sample_messages = None
        self.users = None
        self.groups = None
        self.group_members = None
        self.business_accounts = None
        self.user_business_history = None
        self.message_history = None
        self.message_events = None
        self.images = None
        self.voice_notes = None
        self.daily_summary = None

        self.users_dict = {}
        self.groups_dict = {}
        self.group_members_dict = {}
        self.business_dict = {}
        self.user_business_dict = {}
        self.message_history_dict = {}
        self.message_events_dict = {}
        self.images_dict = {}
        self.voice_notes_dict = {}

    def load_all(self):
        """Loads all CSV dataset files into memory and builds fast lookup indices."""
        self.messages = pd.read_csv(os.path.join(self.dataset_dir, "messages.csv"))
        
        sample_path = os.path.join(self.dataset_dir, "sample_messages.csv")
        if os.path.exists(sample_path):
            self.sample_messages = pd.read_csv(sample_path)
            
        self.users = pd.read_csv(os.path.join(self.dataset_dir, "users.csv"))
        for _, row in self.users.iterrows():
            self.users_dict[str(row['user_id'])] = row.to_dict()

        self.groups = pd.read_csv(os.path.join(self.dataset_dir, "groups.csv"))
        for _, row in self.groups.iterrows():
            self.groups_dict[str(row['group_id'])] = row.to_dict()

        self.group_members = pd.read_csv(os.path.join(self.dataset_dir, "group_members.csv"))
        for _, row in self.group_members.iterrows():
            key = f"{row['group_id']}_{row['user_id']}"
            self.group_members_dict[key] = row.to_dict()

        self.business_accounts = pd.read_csv(os.path.join(self.dataset_dir, "business_accounts.csv"))
        for _, row in self.business_accounts.iterrows():
            self.business_dict[str(row['business_id'])] = row.to_dict()

        self.user_business_history = pd.read_csv(os.path.join(self.dataset_dir, "user_business_history.csv"))
        for _, row in self.user_business_history.iterrows():
            key = f"{row['user_id']}_{row['business_id']}"
            self.user_business_dict[key] = row.to_dict()

        self.message_history = pd.read_csv(os.path.join(self.dataset_dir, "message_history.csv"))
        for _, row in self.message_history.iterrows():
            self.message_history_dict[str(row['message_id'])] = row.to_dict()

        self.message_events = pd.read_csv(os.path.join(self.dataset_dir, "message_events.csv"))
        for _, row in self.message_events.iterrows():
            msg_id = str(row['message_id'])
            if msg_id not in self.message_events_dict:
                self.message_events_dict[msg_id] = []
            self.message_events_dict[msg_id].append(row.to_dict())

        self.images = pd.read_csv(os.path.join(self.dataset_dir, "images.csv"))
        for _, row in self.images.iterrows():
            self.images_dict[str(row['image_id'])] = row.to_dict()

        self.voice_notes = pd.read_csv(os.path.join(self.dataset_dir, "voice_notes.csv"))
        for _, row in self.voice_notes.iterrows():
            self.voice_notes_dict[str(row['voice_note_id'])] = row.to_dict()

        daily_path = os.path.join(self.dataset_dir, "daily_notification_summary.csv")
        if os.path.exists(daily_path):
            self.daily_summary = pd.read_csv(daily_path)

        print(f"[DataLoader] Successfully loaded {len(self.messages)} incoming messages.")
        return self
