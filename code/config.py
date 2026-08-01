"""
Centralized configuration for the WhatsApp Notification Router project.

This module exposes project-wide filesystem paths using pathlib.
All other modules should import paths from here instead of using
hardcoded strings.
"""

from pathlib import Path

# ---------------------------------------------------------------------
# Project Directories
# ---------------------------------------------------------------------

# code/
CODE_ROOT = Path(__file__).resolve().parent

# project/
PROJECT_ROOT = CODE_ROOT.parent

# dataset/
DATASET_PATH = PROJECT_ROOT / "dataset"

# code/media/
MEDIA_PATH = CODE_ROOT / "media"

# code/output/
OUTPUT_PATH = CODE_ROOT / "output"

# logs/
LOG_PATH = PROJECT_ROOT / "logs"

# ---------------------------------------------------------------------
# Dataset Files
# ---------------------------------------------------------------------

MESSAGES_FILE = DATASET_PATH / "messages.csv"

USERS_FILE = DATASET_PATH / "users.csv"

GROUPS_FILE = DATASET_PATH / "groups.csv"

GROUP_MEMBERS_FILE = DATASET_PATH / "group_members.csv"

BUSINESS_ACCOUNTS_FILE = DATASET_PATH / "business_accounts.csv"

USER_BUSINESS_HISTORY_FILE = DATASET_PATH / "user_business_history.csv"

MESSAGE_HISTORY_FILE = DATASET_PATH / "message_history.csv"

MESSAGE_EVENTS_FILE = DATASET_PATH / "message_events.csv"

IMAGES_FILE = DATASET_PATH / "images.csv"

VOICE_NOTES_FILE = DATASET_PATH / "voice_notes.csv"

DAILY_NOTIFICATION_SUMMARY_FILE = (
    DATASET_PATH / "daily_notification_summary.csv"
)

# ---------------------------------------------------------------------
# Runtime Configuration
# ---------------------------------------------------------------------

LOG_FILE = LOG_PATH / "application.log"

CSV_ENCODING = "utf-8"

CSV_SEPARATOR = ","

APP_NAME = "WhatsApp Message Notification Router"

PHASE = "Phase 1"