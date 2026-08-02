"""
Configuration Management Module

Centralizes all configuration settings for the Message Notification Router.
Uses environment variables with sensible defaults for development.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


@dataclass(frozen=True)
class PathConfig:
    """File system paths configuration."""

    # Base directories
    project_root: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    dataset_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent / "dataset")
    output_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent / "output")
    code_dir: Path = field(default_factory=lambda: Path(__file__).parent)

    # Dataset files
    @property
    def messages_csv(self) -> Path:
        return self.dataset_dir / "messages.csv"

    @property
    def sample_messages_csv(self) -> Path:
        return self.dataset_dir / "sample_messages.csv"

    @property
    def output_csv(self) -> Path:
        return self.dataset_dir / "output.csv"

    @property
    def users_csv(self) -> Path:
        return self.dataset_dir / "users.csv"

    @property
    def groups_csv(self) -> Path:
        return self.dataset_dir / "groups.csv"

    @property
    def group_members_csv(self) -> Path:
        return self.dataset_dir / "group_members.csv"

    @property
    def business_accounts_csv(self) -> Path:
        return self.dataset_dir / "business_accounts.csv"

    @property
    def user_business_history_csv(self) -> Path:
        return self.dataset_dir / "user_business_history.csv"

    @property
    def message_history_csv(self) -> Path:
        return self.dataset_dir / "message_history.csv"

    @property
    def message_events_csv(self) -> Path:
        return self.dataset_dir / "message_events.csv"

    @property
    def images_csv(self) -> Path:
        return self.dataset_dir / "images.csv"

    @property
    def voice_notes_csv(self) -> Path:
        return self.dataset_dir / "voice_notes.csv"

    @property
    def daily_notification_summary_csv(self) -> Path:
        return self.dataset_dir / "daily_notification_summary.csv"

    @property
    def media_images_dir(self) -> Path:
        return self.dataset_dir / "media" / "images"

    @property
    def media_audio_dir(self) -> Path:
        return self.dataset_dir / "media" / "audio"

    @property
    def final_output_csv(self) -> Path:
        return self.output_dir / "output.csv"


@dataclass(frozen=True)
class ModelConfig:
    """LLM and embedding model configuration."""

    # LLM settings
    llm_provider: Literal["openai", "anthropic"] = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "openai")
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o")
    )
    llm_temperature: float = field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.1"))
    )
    llm_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "2048"))
    )

    # Embedding settings
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )

    # API keys (loaded from environment)
    @property
    def openai_api_key(self) -> str | None:
        return os.getenv("OPENAI_API_KEY")

    @property
    def anthropic_api_key(self) -> str | None:
        return os.getenv("ANTHROPIC_API_KEY")


@dataclass(frozen=True)
class SafetyConfig:
    """Safety and scam detection thresholds."""

    # Risk score thresholds
    high_risk_threshold: float = 0.7
    medium_risk_threshold: float = 0.5
    low_risk_threshold: float = 0.3

    # Domain age thresholds (days)
    suspicious_domain_age_days: int = 30

    # Report count thresholds
    high_report_count: int = 20

    # Confidence adjustments
    scam_confidence_boost: float = 0.15
    spam_confidence_boost: float = 0.10
    evidence_confidence_boost: float = 0.10
    ambiguous_confidence_penalty: float = 0.15


@dataclass(frozen=True)
class ProcessingConfig:
    """Processing and performance settings."""

    # Batch processing
    batch_size: int = field(
        default_factory=lambda: int(os.getenv("BATCH_SIZE", "10"))
    )

    # Evidence retrieval
    max_evidence_candidates: int = 10
    max_evidence_results: int = 3
    similarity_threshold: float = 0.5

    # Timeout settings (seconds)
    llm_timeout: int = 60
    ocr_timeout: int = 30
    asr_timeout: int = 60


@dataclass(frozen=True)
class LoggingConfig:
    """Logging configuration."""

    level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO")
    )
    format: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    date_format: str = "%Y-%m-%d %H:%M:%S"
    log_to_file: bool = field(
        default_factory=lambda: os.getenv("LOG_TO_FILE", "false").lower() == "true"
    )
    log_file_path: Path = field(
        default_factory=lambda: Path(__file__).parent.parent / "output" / "router.log"
    )


@dataclass(frozen=True)
class Config:
    """Root configuration container."""

    paths: PathConfig = field(default_factory=PathConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def validate(self) -> tuple[list[str], list[str]]:
        """
        Validate configuration and return errors and warnings.

        Returns:
            Tuple of (errors, warnings)
        """
        errors = []
        warnings = []

        # Check dataset directory exists
        if not self.paths.dataset_dir.exists():
            errors.append(f"Dataset directory not found: {self.paths.dataset_dir}")

        # Check required CSV files exist
        required_files = [
            self.paths.messages_csv,
            self.paths.users_csv,
            self.paths.groups_csv,
            self.paths.business_accounts_csv,
        ]
        for file_path in required_files:
            if not file_path.exists():
                errors.append(f"Required file not found: {file_path}")

        # Warn if no API keys configured (not required for Phase 1)
        if not self.models.openai_api_key and not self.models.anthropic_api_key:
            warnings.append("No LLM API keys configured (required for Phase 2+)")

        return errors, warnings


# Global configuration instance
config = Config()


def get_config() -> Config:
    """Get the global configuration instance."""
    return config


def validate_config() -> bool:
    """
    Validate configuration and log any issues.

    Returns:
        True if configuration is valid (no critical errors), False otherwise
    """
    errors, warnings = config.validate()

    for warning in warnings:
        print(f"Config warning: {warning}")

    for error in errors:
        print(f"Config error: {error}")

    return len(errors) == 0
