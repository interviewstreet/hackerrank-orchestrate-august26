"""Single place to tune paths, thresholds, and weights."""
from pathlib import Path

# --- Paths -----------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "dataset"
MEDIA_DIR = DATASET_DIR / "media"
CACHE_DIR = REPO_ROOT / ".cache"
CACHE_FILE = CACHE_DIR / "media_text.json"

DEFAULT_INPUT = DATASET_DIR / "messages.csv"
DEFAULT_OUTPUT = DATASET_DIR / "output.csv"
SAMPLE_MESSAGES = DATASET_DIR / "sample_messages.csv"

CSV_FILES = {
    "users": DATASET_DIR / "users.csv",
    "groups": DATASET_DIR / "groups.csv",
    "group_members": DATASET_DIR / "group_members.csv",
    "business_accounts": DATASET_DIR / "business_accounts.csv",
    "user_business_history": DATASET_DIR / "user_business_history.csv",
    "message_history": DATASET_DIR / "message_history.csv",
    "message_events": DATASET_DIR / "message_events.csv",
    "images": DATASET_DIR / "images.csv",
    "voice_notes": DATASET_DIR / "voice_notes.csv",
    "daily_notification_summary": DATASET_DIR / "daily_notification_summary.csv",
}

# --- Media -------------------------------------------------------------------
WHISPER_MODEL_SIZE = "tiny"  # tiny/base for CPU speed
TESSERACT_CMD = None  # set to a path string if tesseract isn't on PATH (Windows)

# --- Evidence retrieval ------------------------------------------------------
TFIDF_SIMILARITY_THRESHOLD = 0.18
EVIDENCE_TOP_N = 3

# --- Recipient state -----------------------------------------------------
HIGH_DAILY_LOAD_THRESHOLD = 8  # notifications_sent that day considered "saturated"

# --- Risk signals ----------------------------------------------------------
NEW_SENDER_DOMAIN_AGE_DAYS = 30
HIGH_REPORT_COUNT = 3

# --- Decision thresholds ----------------------------------------------------
# Base confidence bands; nudged up/down by feature agreement in rules_engine.
BASE_CONFIDENCE = 0.75
CONFIDENCE_MIN = 0.5
CONFIDENCE_MAX = 0.95
