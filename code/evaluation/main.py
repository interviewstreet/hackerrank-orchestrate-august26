"""
evaluation/main.py

Simple evaluation script for the WhatsApp Notification Prioritization
System.

Runs the complete notification pipeline over every message in
messages.csv and prints the final formatted output for each message.

This module exists only for evaluation and demonstration purposes.
It contains no business logic.
"""

from ..loader import DatasetLoader
from ..pipeline import NotificationPipeline
from pipeline import NotificationPipeline


def main() -> None:
    """Run the notification pipeline for every message."""

    dataset = DatasetLoader().load()
    pipeline = NotificationPipeline(dataset)

    for message_id in dataset.messages["message_id"]:
        result = pipeline.run(str(message_id))

        print(result.formatted_output.formatted_report)
        print()


if __name__ == "__main__":
    main()

