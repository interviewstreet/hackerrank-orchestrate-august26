"""
Entry point for the WhatsApp Message Notification Router.

Phase 1 Responsibilities
------------------------
- Initialize logging.
- Prepare runtime directories.
- Load and validate all datasets.
- Print dataset summary.

No routing, AI, OCR, retrieval, or output generation is performed here.
"""

from loguru import logger

from config import LOG_PATH, OUTPUT_PATH
from loader import load_datasets, log_dataset_summary
from utils import ensure_directory, setup_logging

from config import APP_NAME, PHASE


def main() -> None:
    """
    Application entry point.
    """

    # -----------------------------------------------------------------
    # Prepare Runtime Directories
    # -----------------------------------------------------------------

    ensure_directory(LOG_PATH)
    ensure_directory(OUTPUT_PATH)

    # -----------------------------------------------------------------
    # Configure Logging
    # -----------------------------------------------------------------

    setup_logging()

    logger.info("=" * 60)
    logger.info(APP_NAME)
    logger.info(f"{PHASE} - Dataset Initialization")
    logger.info("=" * 60)

    try:
        context = load_datasets()

        log_dataset_summary(context)

        logger.success("\nPhase 1 completed successfully.")

    except Exception:
        logger.exception("Application terminated due to an unrecoverable error.")
        raise


if __name__ == "__main__":
    main()