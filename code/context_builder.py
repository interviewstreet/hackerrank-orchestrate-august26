import os
import pandas as pd
import numpy as np

class ContextBuilder:
    def __init__(self, dataset_dir="dataset"):
        self.dataset_dir = dataset_dir
        self.load_data()

    def load_data(self):
        # Load CSVs
        self.users_df = pd.read_csv(os.path.join(self.dataset_dir, "users.csv"))
        self.groups_df = pd.read_csv(os.path.join(self.dataset_dir, "groups.csv"))
        self.group_members_df = pd.read_csv(os.path.join(self.dataset_dir, "group_members.csv"))
        self.business_df = pd.read_csv(os.path.join(self.dataset_dir, "business_accounts.csv"))
        self.user_business_df = pd.read_csv(os.path.join(self.dataset_dir, "user_business_history.csv"))
        self.message_history_df = pd.read_csv(os.path.join(self.dataset_dir, "message_history.csv"))
        self.message_events_df = pd.read_csv(os.path.join(self.dataset_dir, "message_events.csv"))
        self.images_df = pd.read_csv(os.path.join(self.dataset_dir, "images.csv"))
        self.voice_notes_df = pd.read_csv(os.path.join(self.dataset_dir, "voice_notes.csv"))
        self.daily_summary_df = pd.read_csv(os.path.join(self.dataset_dir, "daily_notification_summary.csv"))

        # Build merged history with events
        self.merged_history = pd.merge(
            self.message_history_df,
            self.message_events_df,
            on=["user_id", "message_id"],
            how="left"
        )

        # Indexing for fast retrieval
        self.users = self.users_df.set_index("user_id").to_dict(orient="index")
        self.groups = self.groups_df.set_index("group_id").to_dict(orient="index")
        self.business = self.business_df.set_index("business_id").to_dict(orient="index")

    def get_user_context(self, user_id):
        if user_id in self.users:
            return self.users[user_id]
        return {
            "do_not_disturb_window": None,
            "messages_opened_30d": 0,
            "messages_replied_30d": 0,
            "notifications_dismissed_30d": 0,
            "messages_reported_30d": 0
        }

    def get_group_context(self, group_id, user_id):
        grp_info = self.groups.get(group_id, {})
        mem_match = self.group_members_df[
            (self.group_members_df["group_id"] == group_id) &
            (self.group_members_df["user_id"] == user_id)
        ]
        
        mem_info = {}
        if not mem_match.empty:
            mem_info = mem_match.iloc[0].to_dict()

        return {
            "group_name": grp_info.get("group_name", ""),
            "group_type": grp_info.get("group_type", ""),
            "member_count": grp_info.get("member_count", 0),
            "admin_count": grp_info.get("admin_count", 0),
            "user_role": mem_info.get("role", "member"),
            "group_muted_by_user": bool(mem_info.get("group_muted_by_user", 0)),
            "messages_read_30d": mem_info.get("messages_read_30d", 0),
            "replies_sent_30d": mem_info.get("replies_sent_30d", 0),
            "notifications_dismissed_30d": mem_info.get("notifications_dismissed_30d", 0)
        }

    def is_group_admin(self, group_id, sender_user_id):
        if not group_id or not sender_user_id:
            return False
        mem_match = self.group_members_df[
            (self.group_members_df["group_id"] == group_id) &
            (self.group_members_df["user_id"] == sender_user_id)
        ]
        if not mem_match.empty:
            return mem_match.iloc[0].get("role") == "admin"
        return False

    def get_business_context(self, business_id, user_id):
        biz_info = self.business.get(business_id, {})
        
        official_domain = str(biz_info.get("official_domain", "")).lower()
        sender_domain = str(biz_info.get("domain_used_by_sender", "")).lower()
        verified = bool(biz_info.get("verified", 0))
        sender_age = biz_info.get("domain_used_by_sender_age_days", 0)

        # Domain spoofing: unverified business using a brand mismatch domain with low domain age
        is_domain_spoofed = (
            not verified and 
            official_domain and 
            sender_domain and 
            official_domain != "nan" and 
            sender_domain != "nan" and 
            official_domain != sender_domain and 
            "wame" not in sender_domain and
            sender_age < 365
        )

        ub_match = self.user_business_df[
            (self.user_business_df["user_id"] == user_id) &
            (self.user_business_df["business_id"] == business_id)
        ]
        ub_info = {}
        if not ub_match.empty:
            ub_info = ub_match.iloc[0].to_dict()

        return {
            "display_name": biz_info.get("display_name", ""),
            "brand_name": biz_info.get("brand_name", ""),
            "category": biz_info.get("category", ""),
            "verified": verified,
            "official_domain": official_domain,
            "domain_used_by_sender": sender_domain,
            "is_domain_spoofed": is_domain_spoofed,
            "account_age_days": biz_info.get("account_age_days", 0),
            "user_reports_30d": biz_info.get("user_reports_30d", 0),
            "why_user_knows_account": ub_info.get("why_user_knows_account", "none"),
            "allows_promotions": bool(ub_info.get("allows_promotions", 1)),
            "promotions_opted_out_at": ub_info.get("promotions_opted_out_at"),
            "activity_count_180d": ub_info.get("activity_count_180d", 0),
            "messages_opened_30d": ub_info.get("messages_opened_30d", 0),
            "messages_dismissed_30d": ub_info.get("messages_dismissed_30d", 0),
            "messages_replied_30d": ub_info.get("messages_replied_30d", 0)
        }

    def find_evidence_message_ids(self, msg_row, full_text=""):
        user_id = msg_row.get("user_id")
        conv_type = msg_row.get("conversation_type")
        group_id = msg_row.get("group_id")
        biz_id = msg_row.get("business_id")
        sender_id = msg_row.get("sender_user_id")

        user_hist = self.merged_history[self.merged_history["user_id"] == user_id]
        if user_hist.empty or not full_text:
            return "none"

        cand_hist = user_hist.copy()
        if conv_type == "business" and pd.notna(biz_id):
            b_sub = cand_hist[cand_hist["business_id"] == biz_id]
            if not b_sub.empty:
                cand_hist = b_sub
        elif conv_type == "group" and pd.notna(group_id):
            g_sub = cand_hist[cand_hist["group_id"] == group_id]
            if not g_sub.empty:
                cand_hist = g_sub
        elif conv_type == "personal" and pd.notna(sender_id):
            p_sub = cand_hist[cand_hist["sender_user_id"] == sender_id]
            if not p_sub.empty:
                cand_hist = p_sub

        texts = cand_hist["message_text"].fillna("").tolist()
        if not any(texts):
            return "none"

        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            
            vec = TfidfVectorizer(stop_words="english").fit(texts + [full_text])
            h_vecs = vec.transform(texts)
            m_vec = vec.transform([full_text])
            sims = cosine_similarity(m_vec, h_vecs)[0]

            best_idx = sims.argsort()[::-1]
            matches = []
            for idx in best_idx:
                if sims[idx] >= 0.05:
                    matches.append(cand_hist.iloc[idx]["message_id"])
                    if len(matches) == 2:
                        break
            return ";".join(matches) if matches else "none"
        except Exception:
            return "none"
