"""
loader.py

Responsible ONLY for:
    - Validating the dataset directory
    - Validating that every required CSV file exists
    - Loading every CSV exactly once
    - Returning all loaded DataFrames in a structured Dataset object

This module intentionally contains NO business logic, NO preprocessing,
and NO data transformation. It is a pure data-loading layer used by all
downstream modules (context_builder.py, retriever.py, reasoner.py, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

#: Default dataset directory, computed relative to this file's location
#: (code/loader.py -> ../dataset) so that the loader works regardless of
#: the current working directory the program is executed from.
DEFAULT_DATASET_DIR: Path = Path(__file__).resolve().parent.parent / "dataset"


@dataclass
class Dataset:
    """
    Structured container holding every DataFrame loaded from the dataset
    directory.

    Each attribute corresponds 1:1 with a CSV file in the dataset folder.
    No transformation is applied to any of these DataFrames; they are
    exact in-memory representations of the source CSV files.
    """

    messages: pd.DataFrame
    sample_messages: pd.DataFrame
    users: pd.DataFrame
    groups: pd.DataFrame
    group_members: pd.DataFrame
    business_accounts: pd.DataFrame
    user_business_history: pd.DataFrame
    message_history: pd.DataFrame
    message_events: pd.DataFrame
    images: pd.DataFrame
    voice_notes: pd.DataFrame
    daily_notification_summary: pd.DataFrame


class DatasetLoader:
    """
    Loads all dataset CSV files from a given dataset directory and
    returns them as a structured Dataset object.

    This class performs directory validation, required-file validation,
    and CSV loading only. It does not perform any preprocessing,
    cleaning, or business logic.
    """

    #: Mapping of Dataset attribute name -> expected CSV filename.
    #: This is the single source of truth for which files are required
    #: and how they map onto the Dataset dataclass fields.
    REQUIRED_FILES: dict[str, str] = {
        "messages": "messages.csv",
        "sample_messages": "sample_messages.csv",
        "users": "users.csv",
        "groups": "groups.csv",
        "group_members": "group_members.csv",
        "business_accounts": "business_accounts.csv",
        "user_business_history": "user_business_history.csv",
        "message_history": "message_history.csv",
        "message_events": "message_events.csv",
        "images": "images.csv",
        "voice_notes": "voice_notes.csv",
        "daily_notification_summary": "daily_notification_summary.csv",
    }

    def __init__(self, dataset_dir: str | Path = DEFAULT_DATASET_DIR) -> None:
        """
        Initialize the DatasetLoader.

        Args:
            dataset_dir: Path to the dataset directory. Defaults to a
                path resolved relative to this file's location
                (code/loader.py -> ../dataset), so the loader behaves
                consistently regardless of the current working
                directory. User-relative paths (e.g. "~/dataset") are
                supported.
        """
        self._dataset_dir: Path = Path(dataset_dir).expanduser().resolve()

    @property
    def dataset_dir(self) -> Path:
        """Return the resolved dataset directory path."""
        return self._dataset_dir

    @property
    def media_dir(self) -> Path:
        """
        Return the resolved media directory path (dataset/media).

        This is exposed only as a path reference for downstream modules
        (e.g. media_processor.py). No media files are loaded, validated,
        or processed here.
        """
        return self._dataset_dir / "media"

    def load(self) -> Dataset:
        """
        Validate the dataset directory and required files, then load
        every CSV exactly once.

        Returns:
            Dataset: A structured object exposing every loaded
                DataFrame as an attribute.

        Raises:
            FileNotFoundError: If the dataset directory or any required
                CSV file is missing.
        """
        self._validate_dataset_directory()
        self._validate_required_files()

        loaded_frames: dict[str, pd.DataFrame] = {
            attribute_name: self._load_csv(file_name)
            for attribute_name, file_name in self.REQUIRED_FILES.items()
        }

        return Dataset(**loaded_frames)

    def _validate_dataset_directory(self) -> None:
        """
        Ensure the dataset directory exists and is a directory.

        Raises:
            FileNotFoundError: If the dataset directory does not exist
                or is not a directory.
        """
        if not self._dataset_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory does not exist:\n{self._dataset_dir}"
            )

        if not self._dataset_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset path exists but is not a directory:\n"
                f"{self._dataset_dir}"
            )

    def _validate_required_files(self) -> None:
        """
        Ensure every required CSV file exists inside the dataset
        directory.

        Raises:
            FileNotFoundError: If one or more required CSV files are
                missing. All missing files are reported together.
        """
        missing_files: list[Path] = [
            self._dataset_dir / file_name
            for file_name in self.REQUIRED_FILES.values()
            if not (self._dataset_dir / file_name).is_file()
        ]

        if missing_files:
            missing_list = "\n".join(str(path) for path in missing_files)
            raise FileNotFoundError(
                f"Required dataset file(s) missing:\n{missing_list}"
            )

    def _load_csv(self, file_name: str) -> pd.DataFrame:
        """
        Load a single CSV file from the dataset directory.

        Args:
            file_name: Name of the CSV file (relative to the dataset
                directory).

        Returns:
            pd.DataFrame: The loaded, unmodified DataFrame.

        Raises:
            FileNotFoundError: If the file does not exist at the
                expected path (defensive check in addition to
                _validate_required_files).
        """
        file_path = self._dataset_dir / file_name

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Required dataset file missing:\n{file_path}"
            )

        return pd.read_csv(
            file_path,
            encoding="utf-8",
            low_memory=False,
        )


def load_dataset(dataset_dir: str | Path = DEFAULT_DATASET_DIR) -> Dataset:
    """
    Convenience function for loading the dataset without manually
    instantiating DatasetLoader.

    Args:
        dataset_dir: Path to the dataset directory. Defaults to a path
            resolved relative to this file's location.

    Returns:
        Dataset: A structured object exposing every loaded DataFrame.
    """
    return DatasetLoader(dataset_dir).load()