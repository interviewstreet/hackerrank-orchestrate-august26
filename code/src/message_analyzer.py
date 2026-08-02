import re


class MessageAnalyzer:

    def __init__(self):
        self.categories = [
            "personal",
            "urgent",
            "event",
            "payment",
            "business_update",
            "promotion",
            "greeting",
            "forward",
            "spam",
            "scam",
            "unknown"
        ]

    def get_text(self, message):

        for column in [
            "message_text",
            "text",
            "content",
            "body"
        ]:

            if column in message:
                value = message[column]

                if value is not None:
                    return str(value)

        return ""

    def analyze(self, context):

        message = context.get(
            "message",
            {}
        )

        text = self.get_text(message)

        text_lower = text.lower().strip()

        result = {
            "message_type": "unknown",
            "urgency": 0.0,
            "spam_risk": 0.0,
            "scam_risk": 0.0,
            "promotion_score": 0.0,
            "text": text
        }

        if not text_lower:
            return result

        # Scam
        scam_words = [
            "you won",
            "winner",
            "lottery",
            "claim prize",
            "otp",
            "verify your account",
            "click this link",
            "urgent payment",
            "bank account",
            "send money"
        ]

        scam_count = sum(
            word in text_lower
            for word in scam_words
        )

        if scam_count > 0:
            result["scam_risk"] = min(
                1.0,
                scam_count * 0.25
            )

        # Spam
        spam_words = [
            "free",
            "offer",
            "limited time",
            "buy now",
            "subscribe",
            "click here"
        ]

        spam_count = sum(
            word in text_lower
            for word in spam_words
        )

        if spam_count > 0:
            result["spam_risk"] = min(
                1.0,
                spam_count * 0.2
            )

        # Promotion
        promotion_words = [
            "discount",
            "sale",
            "offer",
            "coupon",
            "deal",
            "cashback",
            "off"
        ]

        if any(
            word in text_lower
            for word in promotion_words
        ):
            result["promotion_score"] = 0.8
            result["message_type"] = "promotion"

        # Urgent
        urgent_words = [
            "urgent",
            "emergency",
            "immediately",
            "asap",
            "critical",
            "important",
            "help",
            "call me now"
        ]

        urgent_count = sum(
            word in text_lower
            for word in urgent_words
        )

        if urgent_count > 0:
            result["urgency"] = min(
                1.0,
                urgent_count * 0.3
            )
            result["message_type"] = "urgent"

        # Payment
        payment_words = [
            "payment",
            "bill",
            "invoice",
            "due",
            "transaction",
            "paid",
            "refund"
        ]

        if any(
            word in text_lower
            for word in payment_words
        ):
            result["message_type"] = "payment"

        # Event
        event_words = [
            "meeting",
            "event",
            "appointment",
            "schedule",
            "tomorrow",
            "today",
            "rescheduled",
            "cancelled"
        ]

        if any(
            word in text_lower
            for word in event_words
        ):
            result["message_type"] = "event"

        # Greeting
        greeting_words = [
            "hello",
            "hi",
            "hey",
            "good morning",
            "good evening",
            "happy birthday"
        ]

        if any(
            word in text_lower
            for word in greeting_words
        ):
            result["message_type"] = "greeting"

        # Forwarded message
        forwarded_count = message.get(
            "forwarded_count",
            0
        )

        if forwarded_count:

            try:
                if int(forwarded_count) > 0:
                    result["message_type"] = "forward"
            except:
                pass

        # Scam overrides everything
        if result["scam_risk"] >= 0.5:
            result["message_type"] = "scam"

        return result