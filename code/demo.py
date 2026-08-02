"""
demo.py
=======

Minimal usage demonstration for the WhatsApp Notification Prioritization
System.

This module is not imported by any pipeline stage and is not part of the
pipeline architecture. It contains no business logic; it exists purely as
an example application demonstrating the public API of
``loader.DatasetLoader`` and ``pipeline.NotificationPipeline``.

Unlike the rest of the project, this module intentionally performs
printing, since displaying the final report is the point of a
demonstration script. It intentionally performs no exception handling,
logging, or configuration, and should remain extremely small.
"""

from loader import DatasetLoader
from pipeline import NotificationPipeline

#: Example message identifier used for demonstration.
EXAMPLE_MESSAGE_ID: str = "msg_091"


def main() -> None:
    """
    Demonstrate the public API of the WhatsApp Notification
    Prioritization System library.

    Loads the dataset, constructs the pipeline, processes one example
    message, and prints the formatted report. Intentionally performs no
    exception handling, so pipeline failures propagate to the caller
    unchanged. Demonstrates only the public API exposed by
    ``DatasetLoader`` and ``NotificationPipeline``; no pipeline stage is
    used directly.
    """
    # Load the dataset.
    loader = DatasetLoader()
    dataset = loader.load()

    # Construct the notification pipeline.
    pipeline = NotificationPipeline(dataset)

    # Process one message.
    result = pipeline.run(EXAMPLE_MESSAGE_ID)

    # Display the formatted report.
    print(result.formatted_output.formatted_report)


if __name__ == "__main__":
    main()