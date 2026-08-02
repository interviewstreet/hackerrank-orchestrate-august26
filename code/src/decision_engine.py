class DecisionEngine:

    def decide(
        self,
        context,
        analysis,
        evidence
    ):

        message_type = analysis[
            "message_type"
        ]

        urgency = analysis[
            "urgency"
        ]

        spam_risk = analysis[
            "spam_risk"
        ]

        scam_risk = analysis[
            "scam_risk"
        ]

        promotion_score = analysis[
            "promotion_score"
        ]

        message = context.get(
            "message",
            {}
        )

        conversation_type = str(
            message.get(
                "conversation_type",
                ""
            )
        ).lower()

        forwarded_count = message.get(
            "forwarded_count",
            0
        )

        try:
            forwarded_count = int(
                forwarded_count
            )
        except:
            forwarded_count = 0

        # --------------------------------
        # Rule 1: Scam
        # --------------------------------

        if scam_risk >= 0.5:

            return {
                "action": "mute",
                "message_type": "scam",
                "reason": (
                    "The message shows "
                    "potential scam or fraud indicators."
                ),
                "confidence": 0.90,
                "evidence_message_ids": evidence
            }

        # --------------------------------
        # Rule 2: Urgent
        # --------------------------------

        if urgency >= 0.6:

            return {
                "action": "notify",
                "message_type": "urgent",
                "reason": (
                    "The message contains "
                    "potentially urgent information."
                ),
                "confidence": 0.85,
                "evidence_message_ids": evidence
            }

        # --------------------------------
        # Rule 3: Spam
        # --------------------------------

        if spam_risk >= 0.7:

            return {
                "action": "mute",
                "message_type": "spam",
                "reason": (
                    "The message contains "
                    "strong spam indicators."
                ),
                "confidence": 0.85,
                "evidence_message_ids": evidence
            }

        # --------------------------------
        # Rule 4: Promotion
        # --------------------------------

        if promotion_score >= 0.7:

            return {
                "action": "digest",
                "message_type": "promotion",
                "reason": (
                    "The message appears to be "
                    "a promotional or marketing message."
                ),
                "confidence": 0.80,
                "evidence_message_ids": evidence
            }

        # --------------------------------
        # Rule 5: Payment
        # --------------------------------

        if message_type == "payment":

            return {
                "action": "notify",
                "message_type": "payment",
                "reason": (
                    "The message contains "
                    "payment or transaction information."
                ),
                "confidence": 0.82,
                "evidence_message_ids": evidence
            }

        # --------------------------------
        # Rule 6: Personal
        # --------------------------------

        if conversation_type == "individual":

            return {
                "action": "notify",
                "message_type": (
                    "personal"
                    if message_type == "unknown"
                    else message_type
                ),
                "reason": (
                    "The message is from "
                    "a direct conversation."
                ),
                "confidence": 0.75,
                "evidence_message_ids": evidence
            }

        # --------------------------------
        # Rule 7: Forwarded content
        # --------------------------------

        if forwarded_count > 0:

            return {
                "action": "digest",
                "message_type": "forward",
                "reason": (
                    "The message is forwarded "
                    "content and may not require "
                    "an immediate notification."
                ),
                "confidence": 0.70,
                "evidence_message_ids": evidence
            }

        # --------------------------------
        # Rule 8: Events
        # --------------------------------

        if message_type == "event":

            return {
                "action": "notify",
                "message_type": "event",
                "reason": (
                    "The message contains "
                    "potentially time-sensitive event information."
                ),
                "confidence": 0.78,
                "evidence_message_ids": evidence
            }

        # --------------------------------
        # Default
        # --------------------------------

        return {
            "action": "digest",
            "message_type": (
                "unknown"
                if message_type == "unknown"
                else message_type
            ),
            "reason": (
                "The message does not appear "
                "to require immediate attention."
            ),
            "confidence": 0.60,
            "evidence_message_ids": evidence
        }