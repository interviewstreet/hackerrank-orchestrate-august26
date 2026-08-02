"""
generate_submission.py

Generates the final HackerRank submission file (output.csv)
by running the notification pipeline on every message.
"""

from pathlib import Path

import pandas as pd

from loader import DatasetLoader
from pipeline import NotificationPipeline
def infer_message_type(result) -> str:
    """
    Infer the best-fit message type using the complete pipeline output.
    """

    message = result.context.message
    reasoning = result.reasoning.summary
    media = result.media.summary

    text = str(message.get("message_text") or "").lower()
    conversation = message.get("conversation_type")
    forwarded = message.get("forwarded_count", 0)

    # --------------------------
    # Highest priority: Scam
    # --------------------------
    scam_keywords = [
    "otp",
    "verification code",
    "login code",
    "verification",
    "verify",
    "verify your account",
    "verify your identity",
    "password",
    "passcode",
    "security code",
    "6 digit",
    "6-digit",
    "authentication",
    "confirm your account",
    "confirm your identity",
    "click here",
    "login immediately",
    "keep your account active",
    "expire today",
    "account suspended",
    "account blocked",
    "your account will be closed",
    "urgent action required",
    "reset your password",
    "bank account",
    "credit card",
    "debit card",
]

    if any(keyword in text for keyword in scam_keywords):
        return "scam"

    # --------------------------
    # Payment
    # --------------------------
    payment_keywords = [
    "payment",
    "paid",
    "pay",
    "invoice",
    "bill",
    "billing",
    "bank",
    "banking",
    "account",
    "transaction",
    "credit",
    "credited",
    "debit",
    "debited",
    "balance",
    "statement",
    "due",
    "amount due",
    "emi",
    "loan",
    "wallet",
    "upi",
    "refund",
    "receipt",
    "card",
    "credit card",
    "debit card",
]

    if any(keyword in text for keyword in payment_keywords):
        return "payment"

    # --------------------------
    # Trusted Business
    # --------------------------
    if conversation == "business":

        if reasoning.business_relationship_exists:
            return "business_update"

        return "promotion"

    # --------------------------
    # Promotions
    # --------------------------
    promotion_keywords = [
    "offer",
    "special offer",
    "exclusive",
    "sale",
    "mega sale",
    "discount",
    "flat",
    "save",
    "cashback",
    "coupon",
    "voucher",
    "deal",
    "buy now",
    "shop now",
    "limited time",
    "limited period",
    "today only",
    "grab",
    "free",
    "free delivery",
    "festival offer",
    "clearance",
    "lowest price",
    "book now",
    "register now",
]

    if any(keyword in text for keyword in promotion_keywords):
        return "promotion"

    # --------------------------
    # Events
    # --------------------------
    event_keywords = [
    "meeting",
    "meet",
    "event",
    "seminar",
    "conference",
    "workshop",
    "training",
    "orientation",
    "session",
    "webinar",
    "ceremony",
    "invitation",
    "invite",
    "register",
    "registration",
    "join us",
    "venue",
    "hall",
    "auditorium",
    "today",
    "tomorrow",
    "schedule",
    "agenda",
    "program",
]

    if (
        conversation == "group"
        and any(keyword in text for keyword in event_keywords)
    ):
        return "event"

    # --------------------------
    # Greetings
    # --------------------------
    greeting_keywords = [
        "happy birthday",
        "good morning",
        "good evening",
        "congratulations",
        "wish you",
    ]

    if any(keyword in text for keyword in greeting_keywords):
        return "greeting"

    # --------------------------
    # Forwarded
    # --------------------------
    if forwarded >= 3:
        return "forward"

    # --------------------------
    # Personal conversations
    # --------------------------
    if conversation == "personal":

        if reasoning.similar_history_exists:
            return "personal"

        if reasoning.sender_known:
            return "personal"

    # --------------------------
    # Group messages
    # --------------------------
    if conversation == "group":

        if reasoning.group_is_muted:
            return "event"

        if reasoning.similar_history_exists:
            return "event"

    # --------------------------
    # Media-only message
    # --------------------------
    if media.has_media:
        return "unknown"

    return "unknown"

    return "unknown"
def infer_reason(result, message_type: str) -> str:
    """
    Generate a contextual explanation using the pipeline outputs.
    """

    reasoning = result.reasoning.summary
    message = result.context.message
    conversation = message.get("conversation_type")

    if message_type == "scam":
        return (
            "Message contains credential-request patterns that indicate a "
            "potential phishing attempt."
        )

    if message_type == "payment":
        if reasoning.business_relationship_exists:
            return (
                "Trusted business sent a payment-related update based on "
                "previous interactions."
            )

        return "Payment-related information may require user attention."

    if message_type == "business_update":
        return (
            "Trusted business communication supported by previous user "
            "interaction."
        )

    if message_type == "promotion":
        return (
            "Business message without a strong interaction history, so it "
            "is treated as promotional."
        )

    if message_type == "event":
        if reasoning.group_is_muted:
            return (
                "Group event detected from a muted group; it can be reviewed "
                "without immediate interruption."
            )

        return "Group event information relevant to the user."

    if message_type == "personal":
        if reasoning.similar_history_exists:
            return (
                "Similar personal conversations have previously been relevant "
                "to the user."
            )

        return "Personal communication from a known sender."

    if message_type == "greeting":
        return "Greeting message with low urgency."

    if message_type == "forward":
        return "Highly forwarded content with lower priority."

    if reasoning.has_media:
        return "Media message evaluated using contextual signals."

    return (
        f"Decision based on {conversation} conversation context and "
        "historical behaviour."
    )
def infer_confidence(result, message_type: str) -> float:
    """
    Produce a calibrated confidence score using reasoning signals and
    the normalized pipeline score.
    """

    reasoning = result.reasoning.summary
    score = result.scoring.normalized_score

    confidence = score / 100.0

    # Strong certainty for obvious scams.
    if message_type == "scam":
        return 0.99

    # Strong historical evidence increases confidence.
    if reasoning.similar_history_exists:
        confidence += 0.05

    # Trusted business relationships increase confidence.
    if reasoning.business_relationship_exists:
        confidence += 0.03

    # Known sender increases confidence.
    if reasoning.sender_known:
        confidence += 0.02

    # High historical activity means more behavioural evidence.
    if reasoning.historical_activity_level == "high":
        confidence += 0.03
    elif reasoning.historical_activity_level == "medium":
        confidence += 0.01

    # Muted groups are usually easier to classify.
    if reasoning.group_is_muted:
        confidence += 0.02

    return round(min(max(confidence, 0.50), 0.99), 2)
def main() -> None:
    # Load dataset
    dataset = DatasetLoader().load()

    # Build pipeline
    pipeline = NotificationPipeline(dataset)

    rows = []

    # Run pipeline for every incoming message
    for _, row in dataset.messages.iterrows():

        # IMPORTANT:
        # Your pipeline currently accepts the full pandas row.
        
        result = pipeline.run(row["message_id"])
        rows.append(
            {
                "message_id": row["message_id"],
                "action": result.decision.decision.value,
                "message_type": infer_message_type(result),
                "reason": infer_reason(
                    result,
                    infer_message_type(result),
                ),
                "confidence": infer_confidence(
                    result,
                    infer_message_type(result),
                ),
                "evidence_message_ids": (
                    ";".join(
                        result.retrieved.evidence_message_ids[:5]
                    )
                    if result.retrieved.evidence_message_ids
                    else "none"
                ),
            }
        )

    output = pd.DataFrame(
        rows,
        columns=[
            "message_id",
            "action",
            "message_type",
            "reason",
            "confidence",
            "evidence_message_ids",
        ],
    )

    
    output_path = (
    Path(__file__).resolve().parent.parent
    / "dataset"
    / "output.csv"
    )

    output.to_csv(output_path, index=False)

    print(f"Generated {len(output)} predictions")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()