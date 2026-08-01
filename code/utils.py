"""
Shared utility functions for the WhatsApp Notification Router project.
"""

from pathlib import Path
from typing import Iterable

import pandas as pd
from loguru import logger

from config import (
    CSV_ENCODING,
    CSV_SEPARATOR,
    LOG_FILE,
    LOG_PATH,
)


def setup_logging() -> None:
    """
    Configure application logging.

    Logs are written to both the console and a rotating log file.
    """

    LOG_PATH.mkdir(parents=True, exist_ok=True)

    logger.remove()

    logger.add(
        sink=lambda message: print(message, end=""),
        level="INFO",
    )

    logger.add(
        LOG_FILE,
        rotation="5 MB",
        retention="7 days",
        level="INFO",
        enqueue=True,
    )


def ensure_directory(path: Path) -> None:
    """
    Create a directory if it does not already exist.

    Parameters
    ----------
    path : Path
        Directory to create.
    """

    path.mkdir(parents=True, exist_ok=True)


def verify_file_exists(file_path: Path) -> None:
    """
    Verify that a dataset file exists.

    Parameters
    ----------
    file_path : Path
        Path to the dataset.

    Raises
    ------
    FileNotFoundError
        If the dataset file does not exist.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )


def load_csv(file_path: Path) -> pd.DataFrame:
    """
    Load a CSV file into a pandas DataFrame.

    Parameters
    ----------
    file_path : Path
        CSV file location.

    Returns
    -------
    pd.DataFrame
        Loaded dataframe.
    """

    verify_file_exists(file_path)

    dataframe = pd.read_csv(
        file_path,
        encoding=CSV_ENCODING,
        sep=CSV_SEPARATOR,
    )

    return dataframe


def validate_columns(
    dataframe: pd.DataFrame,
    required_columns: Iterable[str],
    dataset_name: str,
) -> None:
    """
    Validate that a dataframe contains all required columns.

    Parameters
    ----------
    dataframe : pd.DataFrame
        Dataset to validate.

    required_columns : Iterable[str]
        Required column names.

    dataset_name : str
        Human-readable dataset name.

    Raises
    ------
    ValueError
        If required columns are missing.
    """

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing required columns: "
            f"{', '.join(missing_columns)}"
        )