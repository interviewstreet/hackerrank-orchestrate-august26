import pandas as pd


class ContextBuilder:

    def __init__(self, data):
        self.data = data

    @staticmethod
    def _find_value(row, possible_columns):

        for column in possible_columns:
            if column in row.index:
                value = row[column]

                if pd.notna(value):
                    return value

        return None

    @staticmethod
    def _filter(df, column, value):

        if df is None or df.empty:
            return pd.DataFrame()

        if column not in df.columns:
            return pd.DataFrame()

        if value is None:
            return pd.DataFrame()

        return df[df[column].astype(str) == str(value)]

    def build_context(self, message):

        message_id = self._find_value(
            message,
            ["message_id", "id"]
        )

        user_id = self._find_value(
            message,
            ["user_id", "recipient_user_id"]
        )

        sender_user_id = self._find_value(
            message,
            ["sender_user_id", "sender_id"]
        )

        group_id = self._find_value(
            message,
            ["group_id"]
        )

        business_id = self._find_value(
            message,
            ["business_id"]
        )

        context = {
            "message": message.to_dict(),
            "user": {},
            "sender": {},
            "group": {},
            "business": {},
            "business_history": [],
            "message_history": [],
            "message_events": [],
            "group_membership": [],
            "media": {},
            "notification_summary": {}
        }

        # User
        users = self.data.get("users")

        if users is not None and not users.empty:
            user_match = self._filter(
                users,
                "user_id",
                user_id
            )

            if not user_match.empty:
                context["user"] = (
                    user_match.iloc[0].to_dict()
                )

        # Sender
        if sender_user_id is not None:

            sender_match = self._filter(
                users,
                "user_id",
                sender_user_id
            )

            if not sender_match.empty:
                context["sender"] = (
                    sender_match.iloc[0].to_dict()
                )

        # Group
        groups = self.data.get("groups")

        if group_id is not None:

            group_match = self._filter(
                groups,
                "group_id",
                group_id
            )

            if not group_match.empty:
                context["group"] = (
                    group_match.iloc[0].to_dict()
                )

        # Group membership
        group_members = self.data.get("group_members")

        if (
            group_members is not None
            and not group_members.empty
        ):

            membership = group_members

            if "user_id" in membership.columns:
                membership = membership[
                    membership["user_id"].astype(str)
                    == str(user_id)
                ]

            if (
                group_id is not None
                and "group_id" in membership.columns
            ):
                membership = membership[
                    membership["group_id"].astype(str)
                    == str(group_id)
                ]

            context["group_membership"] = (
                membership.to_dict("records")
            )

        # Business
        businesses = self.data.get(
            "business_accounts"
        )

        if business_id is not None:

            business_match = self._filter(
                businesses,
                "business_id",
                business_id
            )

            if not business_match.empty:
                context["business"] = (
                    business_match.iloc[0].to_dict()
                )

        # Business history
        business_history = self.data.get(
            "user_business_history"
        )

        if (
            business_history is not None
            and not business_history.empty
        ):

            history = business_history

            if "user_id" in history.columns:
                history = history[
                    history["user_id"].astype(str)
                    == str(user_id)
                ]

            if (
                business_id is not None
                and "business_id" in history.columns
            ):
                history = history[
                    history["business_id"].astype(str)
                    == str(business_id)
                ]

            context["business_history"] = (
                history.to_dict("records")
            )

        # Message history
        message_history = self.data.get(
            "message_history"
        )

        if (
            message_history is not None
            and not message_history.empty
        ):

            history = message_history

            if "user_id" in history.columns:
                history = history[
                    history["user_id"].astype(str)
                    == str(user_id)
                ]

            # Remove current message
            if "message_id" in history.columns:
                history = history[
                    history["message_id"].astype(str)
                    != str(message_id)
                ]

            # Most recent 20
            context["message_history"] = (
                history.tail(20).to_dict("records")
            )

        # Message events
        events = self.data.get(
            "message_events"
        )

        if (
            events is not None
            and not events.empty
        ):

            event_data = events

            if "user_id" in event_data.columns:
                event_data = event_data[
                    event_data["user_id"].astype(str)
                    == str(user_id)
                ]

            context["message_events"] = (
                event_data.tail(50).to_dict("records")
            )

        # Notification summary
        summary = self.data.get(
            "daily_notification_summary"
        )

        if (
            summary is not None
            and not summary.empty
        ):

            user_summary = self._filter(
                summary,
                "user_id",
                user_id
            )

            if not user_summary.empty:
                context["notification_summary"] = (
                    user_summary.tail(1)
                    .iloc[0]
                    .to_dict()
                )

        # Media
        media_type = self._find_value(
            message,
            ["media_type", "type"]
        )

        media_id = self._find_value(
            message,
            ["media_id"]
        )

        if media_type or media_id:

            context["media"] = {
                "media_type": media_type,
                "media_id": media_id
            }

        return context