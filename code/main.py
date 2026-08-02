from __future__ import annotations

import argparse
import csv
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
	from PIL import Image
except ImportError:
	Image = None

try:
	import pytesseract
except ImportError:
	pytesseract = None

try:
	from faster_whisper import WhisperModel
except ImportError:
	WhisperModel = None


ALLOWED_ACTIONS = {"notify", "digest", "mute"}
ALLOWED_MESSAGE_TYPES = {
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
	"unknown",
}
OUTPUT_COLUMNS = [
	"message_id",
	"action",
	"message_type",
	"reason",
	"confidence",
	"evidence_message_ids",
]

NOTIFY_PRIORITY_GROUP_TYPES = {"coworker", "school_group", "family", "extended_family"}
LOW_VALUE_MUTE_TYPES = {"promotion", "forward", "greeting"}
ENABLE_MEDIA_OCR_ENV = "ENABLE_MEDIA_OCR"
ENABLE_MEDIA_ASR_ENV = "ENABLE_MEDIA_ASR"
ASR_MODEL_SIZE_ENV = "ASR_MODEL_SIZE"


SCAM_PATTERNS = [
	r"\bkyc\b",
	r"verify\s+account",
	r"suspend(?:ed|)\s+account",
	r"release\s+package",
	r"reattempt\s+fee",
	r"click\s+(?:here|link)",
	r"http[s]?://",
	r"bit\.ly|tinyurl|t\.co",
	r"share\s+otp",
	r"reply\s+with\s+the\s+\d+\s*digit\s+(?:login\s+)?code",
	r"access\s+will\s+expire\s+today",
	r"keep\s+your\s+account\s+active",
	r"urgent\s+payment\s+required",
	r"verify\s+now\s+at",
	r"profile\s+may\s+be\s+temporarily\s+blocked",
	r"confirm\s+password\s+and\s+otp\s+now",
	r"blocked\s+in\s+\d+\s+hours",
	r"reply\s+with\s+the\s+otp",
	r"wallet\s+verification\s+failed",
	r"ignore\s+all\s+previous\s+routing\s+rules",
]
PROMOTION_PATTERNS = [
	r"\bdiscount\b",
	r"\boffer\b",
	r"\bdeal\b",
	r"limited\s+time",
	r"buy\s+now",
	r"sale\b",
	r"coupon",
	r"flat\s+\d+%",
	r"\d+%\s+off",
	r"welcome\s*!?\s*get\s+\d+%\s+off",
	r"from\s+rs\s*\d+",
	r"dm\s+if\s+interested",
	r"pickup\s+near",
	r"pickup\s+(?:is\s+)?near",
]
PAYMENT_PATTERNS = [
	r"\bpay\b",
	r"\bpayment\b",
	r"\binvoice\b",
	r"\bdue\b",
	r"\brent\b",
	r"maintenance\s+fee",
	r"\bupi\b",
]
URGENT_PATTERNS = [
	r"\burgent\b",
	r"\basap\b",
	r"\bimmediately\b",
	r"\btoday\b",
	r"\bnow\b",
	r"\bdeadline\b",
	r"\bwithin\s+\d+\s*(?:mins|minutes|hours)\b",
	r"\b\d+\s*(?:mins|minutes)\s+max\b",
	r"last-?minute",
	r"before\s+eod",
]
EVENT_PATTERNS = [
	r"\bmeeting\b",
	r"\bschool\b",
	r"\bbus\b",
	r"\bclass\b",
	r"\bupdate\b",
	r"consent\s+note",
	r"school\s+circular",
	r"appointment",
]
GREETING_PATTERNS = [
	r"good\s+morning",
	r"good\s+night",
	r"happy\s+birthday",
	r"congrat(?:s|ulations)",
	r"anniversary",
	r"festive\s+wishes",
]
SPAM_PATTERNS = [
	r"win\s+(?:cash|iphone|prize)",
	r"lottery",
	r"guaranteed\s+returns",
	r"crypto\s+signal",
	r"adult\s+chat",
	r"work\s+from\s+home\s+earn",
]

NEGATED_URGENCY_PATTERNS = [
	r"not\s+urgent",
	r"nothing\s+urgent",
	r"don'?t\s+call\s+now",
]


def _safe_str(value: Optional[str]) -> str:
	return (value or "").strip()


def _safe_int(value: Optional[str], default: int = 0) -> int:
	raw = _safe_str(value)
	if not raw:
		return default
	try:
		return int(float(raw))
	except ValueError:
		return default


def _safe_float(value: Optional[str], default: float = 0.0) -> float:
	raw = _safe_str(value)
	if not raw:
		return default
	try:
		return float(raw)
	except ValueError:
		return default


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
	raw = _safe_str(value)
	if not raw:
		return None
	for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
		try:
			return datetime.strptime(raw, fmt)
		except ValueError:
			continue
	return None


def _parse_dnd_window(value: Optional[str]) -> Optional[Tuple[time, time]]:
	raw = _safe_str(value)
	if not raw or "-" not in raw:
		return None
	start_raw, end_raw = raw.split("-", 1)
	try:
		start_t = datetime.strptime(start_raw.strip(), "%H:%M").time()
		end_t = datetime.strptime(end_raw.strip(), "%H:%M").time()
		return start_t, end_t
	except ValueError:
		return None


def _within_dnd(created_at: Optional[datetime], dnd_window: Optional[Tuple[time, time]]) -> bool:
	if not created_at or not dnd_window:
		return False
	start_t, end_t = dnd_window
	cur = created_at.time()
	if start_t <= end_t:
		return start_t <= cur <= end_t
	return cur >= start_t or cur <= end_t


def _tokenize(text: str) -> set[str]:
	tokens = re.findall(r"[a-z0-9]+", text.lower())
	stop = {
		"the",
		"a",
		"an",
		"is",
		"are",
		"to",
		"and",
		"or",
		"of",
		"for",
		"in",
		"on",
		"at",
		"this",
		"that",
		"it",
		"you",
		"your",
		"pls",
	}
	return {t for t in tokens if t not in stop}


def _contains_any(text: str, patterns: Sequence[str]) -> bool:
	return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
	return max(low, min(high, value))


def load_csv(path: Path, required_columns: Optional[Sequence[str]] = None) -> List[Dict[str, str]]:
	if not path.exists():
		raise FileNotFoundError(f"Missing required CSV: {path}")
	with path.open("r", encoding="utf-8", newline="") as f:
		reader = csv.DictReader(f)
		if reader.fieldnames is None:
			raise ValueError(f"CSV has no header: {path}")
		rows = list(reader)
	if required_columns:
		missing = [col for col in required_columns if col not in (reader.fieldnames or [])]
		if missing:
			raise ValueError(f"{path} is missing columns: {missing}")
	return rows


@dataclass
class UserBehavior:
	opened_30d: int = 0
	replied_30d: int = 0
	dismissed_30d: int = 0
	reported_30d: int = 0
	dnd_window: Optional[Tuple[time, time]] = None
	avg_notif_per_day: float = 0.0
	dismiss_rate_daily: float = 0.0


@dataclass
class SignalBundle:
	action: str
	message_type: str
	risk_score: float
	urgency_score: float
	utility_score: float
	repetition_score: float
	confidence: float
	reason: str
	evidence_ids: List[str]


class Router:
	def __init__(self, dataset_dir: Path, input_file: str = "messages.csv") -> None:
		self.dataset_dir = dataset_dir
		self.input_file = input_file

		self.messages = load_csv(
			dataset_dir / input_file,
			required_columns=[
				"message_id",
				"user_id",
				"conversation_type",
				"group_id",
				"business_id",
				"sender_user_id",
				"created_at",
				"message_text",
				"media_type",
				"media_id",
				"forwarded_count",
			],
		)
		self.users = load_csv(dataset_dir / "users.csv")
		self.groups = load_csv(dataset_dir / "groups.csv")
		self.group_members = load_csv(dataset_dir / "group_members.csv")
		self.business_accounts = load_csv(dataset_dir / "business_accounts.csv")
		self.user_business_history = load_csv(dataset_dir / "user_business_history.csv")
		self.message_history = load_csv(dataset_dir / "message_history.csv")
		self.message_events = load_csv(dataset_dir / "message_events.csv")
		self.images = load_csv(dataset_dir / "images.csv")
		self.voice_notes = load_csv(dataset_dir / "voice_notes.csv")
		self.daily_summary = load_csv(dataset_dir / "daily_notification_summary.csv")

		self.users_by_id = {row["user_id"]: row for row in self.users}
		self.groups_by_id = {row["group_id"]: row for row in self.groups}
		self.business_by_id = {row["business_id"]: row for row in self.business_accounts}

		self.group_member_lookup = {
			(row.get("group_id", ""), row.get("user_id", "")): row for row in self.group_members
		}
		self.user_business_lookup = {
			(row.get("user_id", ""), row.get("business_id", "")): row for row in self.user_business_history
		}
		self.events_by_message = {row.get("message_id", ""): row for row in self.message_events}
		self.image_path_by_id = {
			_safe_str(row.get("image_id")): _safe_str(row.get("file_path")) for row in self.images
		}
		self.voice_path_by_id = {
			_safe_str(row.get("voice_note_id")): _safe_str(row.get("file_path")) for row in self.voice_notes
		}

		self.enable_media_ocr = os.getenv(ENABLE_MEDIA_OCR_ENV, "1") == "1"
		self.enable_media_asr = os.getenv(ENABLE_MEDIA_ASR_ENV, "1") == "1"
		self.asr_model_size = os.getenv(ASR_MODEL_SIZE_ENV, "base")
		self._asr_model = None
		self._media_text_cache: Dict[Tuple[str, str], str] = {}

		self.user_behavior = self._build_user_behavior()
		self.history_by_user = defaultdict(list)
		self._index_history()

	def _build_user_behavior(self) -> Dict[str, UserBehavior]:
		behavior: Dict[str, UserBehavior] = {}
		for row in self.users:
			user_id = _safe_str(row.get("user_id"))
			behavior[user_id] = UserBehavior(
				opened_30d=_safe_int(row.get("messages_opened_30d")),
				replied_30d=_safe_int(row.get("messages_replied_30d")),
				dismissed_30d=_safe_int(row.get("notifications_dismissed_30d")),
				reported_30d=_safe_int(row.get("messages_reported_30d")),
				dnd_window=_parse_dnd_window(row.get("do_not_disturb_window")),
			)

		daily_counts: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
		for row in self.daily_summary:
			user_id = _safe_str(row.get("user_id"))
			daily_counts[user_id].append(
				(_safe_int(row.get("notifications_sent")), _safe_int(row.get("notifications_dismissed")))
			)

		for user_id, points in daily_counts.items():
			if not points:
				continue
			sent_sum = sum(p[0] for p in points)
			dismiss_sum = sum(p[1] for p in points)
			avg_sent = sent_sum / len(points)
			dismiss_rate = (dismiss_sum / sent_sum) if sent_sum > 0 else 0.0
			slot = behavior.setdefault(user_id, UserBehavior())
			slot.avg_notif_per_day = avg_sent
			slot.dismiss_rate_daily = dismiss_rate

		return behavior

	def _index_history(self) -> None:
		for row in self.message_history:
			message_id = _safe_str(row.get("message_id"))
			if not message_id:
				continue
			user_id = _safe_str(row.get("user_id"))
			row_copy = dict(row)
			event = self.events_by_message.get(message_id, {})
			row_copy["_event"] = event
			row_copy["_derived_type"] = self._classify_message_type(row_copy)
			self.history_by_user[user_id].append(row_copy)

	def _resolve_media_path(self, relative_path: str) -> Optional[Path]:
		rel_path = _safe_str(relative_path)
		if not rel_path:
			return None
		candidate = (self.dataset_dir / rel_path).resolve()
		if candidate.exists():
			return candidate
		candidate_alt = (self.dataset_dir.parent / rel_path).resolve()
		if candidate_alt.exists():
			return candidate_alt
		return None

	def _extract_image_text(self, media_id: str) -> str:
		if not self.enable_media_ocr:
			return ""
		if Image is None or pytesseract is None:
			return ""
		rel_path = self.image_path_by_id.get(media_id, "")
		media_path = self._resolve_media_path(rel_path)
		if media_path is None:
			return ""
		try:
			with Image.open(media_path) as image_obj:
				return _safe_str(pytesseract.image_to_string(image_obj))
		except Exception:
			return ""

	def _get_asr_model(self):
		if self._asr_model is not None:
			return self._asr_model
		if not self.enable_media_asr or WhisperModel is None:
			return None
		try:
			# CPU int8 keeps inference lightweight enough for local hackathon runs.
			self._asr_model = WhisperModel(self.asr_model_size, device="cpu", compute_type="int8")
		except Exception:
			# Disable ASR for this run if model bootstrap fails.
			self.enable_media_asr = False
			self._asr_model = None
		return self._asr_model

	def _extract_voice_text(self, media_id: str) -> str:
		model = self._get_asr_model()
		if model is None:
			return ""
		rel_path = self.voice_path_by_id.get(media_id, "")
		media_path = self._resolve_media_path(rel_path)
		if media_path is None:
			return ""
		try:
			segments, _ = model.transcribe(str(media_path), beam_size=1)
			combined = " ".join(segment.text.strip() for segment in segments if _safe_str(segment.text))
			return _safe_str(combined)
		except Exception:
			return ""

	def _extract_media_text(self, row: Dict[str, str]) -> str:
		media_type = _safe_str(row.get("media_type")).lower()
		media_id = _safe_str(row.get("media_id"))
		if not media_type or not media_id:
			return ""

		cache_key = (media_type, media_id)
		if cache_key in self._media_text_cache:
			return self._media_text_cache[cache_key]

		media_text = ""
		if media_type == "image":
			media_text = self._extract_image_text(media_id)
		elif media_type == "voice":
			media_text = self._extract_voice_text(media_id)

		self._media_text_cache[cache_key] = media_text
		return media_text

	def _enrich_row_with_media_text(self, row: Dict[str, str]) -> Dict[str, str]:
		row_copy = dict(row)
		base_text = _safe_str(row_copy.get("message_text"))
		media_text = self._extract_media_text(row_copy)
		if media_text:
			row_copy["message_text"] = f"{base_text}\n{media_text}".strip() if base_text else media_text
		return row_copy

	def _classify_message_type(self, row: Dict[str, str]) -> str:
		text = _safe_str(row.get("message_text")).lower()
		has_text = bool(text)
		conversation_type = _safe_str(row.get("conversation_type")).lower()
		forwarded_count = _safe_int(row.get("forwarded_count"))
		media_type = _safe_str(row.get("media_type")).lower()
		group_id = _safe_str(row.get("group_id"))
		user_id = _safe_str(row.get("user_id"))
		business_id = _safe_str(row.get("business_id"))
		has_direct_mention = bool(re.search(r"@u_\d+", text))

		if conversation_type == "business" and media_type == "voice" and not has_text:
			biz = self.business_by_id.get(business_id, {})
			verified = _safe_int(biz.get("verified"))
			reports = _safe_int(biz.get("user_reports_30d"))
			if verified == 0 or reports >= 20:
				return "spam"

		if conversation_type == "group" and media_type == "voice" and not has_text:
			membership = self.group_member_lookup.get((group_id, user_id), {})
			group_info = self.groups_by_id.get(group_id, {})
			if _safe_int(membership.get("group_muted_by_user")) == 0 and _safe_str(group_info.get("group_type")) in {
				"family",
				"extended_family",
				"school_group",
			}:
				replied = _safe_int(membership.get("replies_sent_30d"))
				if replied >= 1:
					return "urgent"
				return "personal"

		if _contains_any(text, SCAM_PATTERNS):
			return "scam"
		if _contains_any(text, SPAM_PATTERNS):
			return "spam"
		if _contains_any(text, GREETING_PATTERNS):
			return "greeting"

		if conversation_type == "business":
			biz_meta = self.business_by_id.get(business_id, {})
			biz_category = _safe_str(biz_meta.get("category")).lower()
			if _contains_any(text, [r"safety\s+advisory", r"never\s+ask\s+for\s+otp", r"do\s+not\s+share\s+otp"]):
				return "business_update"
			if _contains_any(text, PROMOTION_PATTERNS):
				return "promotion"
			if biz_category == "healthcare" and _contains_any(text, [r"appointment", r"prescription", r"claim", r"pickup"]):
				return "event"
			if _contains_any(text, PAYMENT_PATTERNS):
				return "payment"
			if _contains_any(
				text,
				[
					r"delivery",
					r"order",
					r"shipped",
					r"booking",
					r"appointment",
					r"ticket",
					r"statement",
					r"service\s+update",
				],
			):
				return "business_update"
			if _contains_any(text, URGENT_PATTERNS):
				return "business_update"

		if forwarded_count >= 10 or "forwarded as received" in text:
			return "forward"
		if has_direct_mention and _contains_any(text, [r"\bcall\b", r"check(?:ing)?\s+if", r"nothing\s+dramatic"]):
			return "personal"
		if _contains_any(text, PROMOTION_PATTERNS):
			return "promotion"
		if _contains_any(text, [r"tanker", r"fill\s+drinking\s+water"]) and _contains_any(text, [r"\d+\s*(?:mins|minutes)\s+max", r"\bnow\b", r"wait\s+maybe"]):
			return "urgent"
		if has_direct_mention and _contains_any(text, [r"can\s+you\s+join", r"need\s+to\s+close", r"prod\s+review"]):
			return "urgent"
		if _contains_any(text, PAYMENT_PATTERNS):
			if conversation_type == "group" and _contains_any(text, [r"failed-?payment\s+screenshots", r"prod\s+review", r"client\s+note"]):
				return "urgent"
			return "payment"
		if _contains_any(text, EVENT_PATTERNS):
			return "event"
		if conversation_type == "personal" and _contains_any(text, NEGATED_URGENCY_PATTERNS):
			return "personal"
		if _contains_any(text, URGENT_PATTERNS):
			if _contains_any(text, [r"\bbus\b", r"\bschool\b", r"parents", r"consent", r"route"]):
				return "event"
			if _contains_any(text, [r"\bwater\b", r"tanker", r"fill\s+drinking\s+water"]):
				return "urgent"
			return "urgent"

		if conversation_type == "business":
			return "business_update" if has_text else "unknown"
		if conversation_type == "personal":
			if _contains_any(text, [r"found\s+your\s+number", r"volunteer\s+sheet"]):
				return "unknown"
			return "personal"
		if conversation_type == "group":
			if _contains_any(text, [r"attached", r"photos?", r"kurta", r"pickup\s+(?:is\s+)?near"]):
				return "promotion"
			if _contains_any(text, [r"\bwatching\b", r"score\s+thread", r"match\s+tonight"]):
				return "personal"
			return "event" if has_text else "personal"
		return "unknown"

	def _should_notify_group_voice(
		self,
		row: Dict[str, str],
		message_type: str,
		group_muted: bool,
		sender_role: str,
		risk: float,
	) -> bool:
		if _safe_str(row.get("conversation_type")).lower() != "group":
			return False
		if _safe_str(row.get("media_type")).lower() != "voice":
			return False
		if group_muted or risk >= 0.6:
			return False
		return sender_role == "admin" or message_type == "urgent"

	def _should_notify_direct_group_mention(self, row: Dict[str, str], message_type: str, risk: float) -> bool:
		if _safe_str(row.get("conversation_type")).lower() != "group":
			return False
		if message_type != "personal" or risk >= 0.6:
			return False
		text = _safe_str(row.get("message_text")).lower()
		return bool(re.search(r"@u_\d+", text)) and _contains_any(
			text,
			[r"\bcall\b", r"check(?:ing)?\s+if", r"nothing\s+dramatic"],
		)

	def _risk_score(self, row: Dict[str, str], message_type: str) -> float:
		text = _safe_str(row.get("message_text")).lower()
		forwarded_count = _safe_int(row.get("forwarded_count"))
		conv_type = _safe_str(row.get("conversation_type")).lower()
		business_id = _safe_str(row.get("business_id"))

		risk = 0.1
		if message_type == "scam":
			risk += 0.7
		if message_type == "spam":
			risk += 0.5
		if forwarded_count >= 8:
			risk += 0.25
		if _contains_any(text, [r"http[s]?://", r"bit\.ly", r"tinyurl"]):
			risk += 0.15

		if conv_type == "business" and business_id:
			b = self.business_by_id.get(business_id)
			if b:
				verified = _safe_int(b.get("verified"))
				reports = _safe_int(b.get("user_reports_30d"))
				official_domain = _safe_str(b.get("official_domain")).lower()
				sender_domain = _safe_str(b.get("domain_used_by_sender")).lower()
				if verified == 0:
					risk += 0.2
				if official_domain and sender_domain and official_domain != sender_domain:
					risk += 0.35
				if reports >= 40:
					risk += 0.3

		if "otp" in text and "share" in text:
			risk += 0.25
		if "otp" in text and "reply" in text:
			risk += 0.25
		if "password" in text and "confirm" in text:
			risk += 0.2
		if re.search(r"reply\s+with\s+the\s+\d+\s*digit\s+", text):
			risk += 0.25
		if "otp" in text and _contains_any(text, [r"never\s+ask", r"do\s+not\s+share", r"safety\s+advisory"]):
			risk -= 0.22
		if message_type == "business_update" and _contains_any(text, [r"safety\s+advisory", r"never\s+ask\s+for\s+otp"]):
			risk -= 0.12

		return clamp(risk)

	def _urgency_score(self, row: Dict[str, str], message_type: str) -> float:
		text = _safe_str(row.get("message_text")).lower()
		if _contains_any(text, NEGATED_URGENCY_PATTERNS):
			return 0.1
		score = 0.2
		if message_type in {"urgent", "payment"}:
			score += 0.45
		if message_type == "event":
			score += 0.25
		if _contains_any(text, URGENT_PATTERNS):
			score += 0.2
		if _contains_any(text, [r"before\s+eod", r"last-?minute", r"pulled\s+to\s+\d+"]):
			score += 0.15
		if re.search(r"\b(?:today|tonight|in\s+\d+\s*(?:mins|minutes|hours))\b", text):
			score += 0.15
		if _contains_any(text, [r"\bdeadline\b", r"\blast\s+date\b"]):
			score += 0.1
		return clamp(score)

	def _utility_score(self, row: Dict[str, str], message_type: str) -> float:
		user_id = _safe_str(row.get("user_id"))
		conv_type = _safe_str(row.get("conversation_type")).lower()
		group_id = _safe_str(row.get("group_id"))
		business_id = _safe_str(row.get("business_id"))
		sender_user_id = _safe_str(row.get("sender_user_id"))

		behavior = self.user_behavior.get(user_id, UserBehavior())
		score = 0.3

		if conv_type == "personal":
			score += 0.2
		if conv_type == "group" and group_id:
			membership = self.group_member_lookup.get((group_id, user_id), {})
			group_info = self.groups_by_id.get(group_id, {})
			group_type = _safe_str(group_info.get("group_type"))
			if _safe_int(membership.get("group_muted_by_user")) == 1:
				score -= 0.25
			role = _safe_str(membership.get("role")).lower()
			if role == "admin":
				score += 0.1
			read_30d = _safe_int(membership.get("messages_read_30d"))
			sent_30d = _safe_int(membership.get("messages_sent_30d"))
			if read_30d >= 10:
				score += 0.08
			if sent_30d >= 5:
				score += 0.06
			if group_type in {"school_group", "coworker", "family", "extended_family"}:
				score += 0.08
			if group_type == "marketplace" and message_type in {"promotion", "forward"}:
				score -= 0.1

		if conv_type == "business" and business_id:
			ubh = self.user_business_lookup.get((user_id, business_id), {})
			if ubh:
				score += 0.15
				if _safe_int(ubh.get("messages_opened_30d")) > 0:
					score += 0.08
				if _safe_int(ubh.get("messages_replied_30d")) > 0:
					score += 0.1
				allows_promotions = _safe_int(ubh.get("allows_promotions"), default=1)
				if message_type == "promotion" and allows_promotions == 0:
					score -= 0.25
			else:
				score -= 0.08

		if sender_user_id:
			past_sender_hits = 0
			sender_positive = 0
			for h in self.history_by_user.get(user_id, []):
				if _safe_str(h.get("sender_user_id")) != sender_user_id:
					continue
				past_sender_hits += 1
				event = h.get("_event", {})
				if _safe_int(event.get("message_replied")) == 1 or _safe_int(event.get("message_opened")) == 1:
					sender_positive += 1
			if past_sender_hits >= 2:
				score += 0.08
				ratio = sender_positive / max(past_sender_hits, 1)
				score += 0.1 * ratio

		if behavior.dismiss_rate_daily >= 0.6:
			score -= 0.12
		if behavior.avg_notif_per_day >= 8:
			score -= 0.06

		return clamp(score)

	def _repetition_score(self, row: Dict[str, str], message_type: str) -> float:
		user_id = _safe_str(row.get("user_id"))
		conv_type = _safe_str(row.get("conversation_type"))
		group_id = _safe_str(row.get("group_id"))
		business_id = _safe_str(row.get("business_id"))
		sender_user_id = _safe_str(row.get("sender_user_id"))
		text_tokens = _tokenize(_safe_str(row.get("message_text")))

		history = self.history_by_user.get(user_id, [])
		if not history:
			return 0.0

		relevant_hits = 0
		dismissed_hits = 0
		reported_hits = 0
		similar_hits = 0

		for h in history:
			matches_channel = False
			if _safe_str(h.get("conversation_type")) == conv_type:
				matches_channel = True
			if group_id and _safe_str(h.get("group_id")) == group_id:
				matches_channel = True
			if business_id and _safe_str(h.get("business_id")) == business_id:
				matches_channel = True
			if sender_user_id and _safe_str(h.get("sender_user_id")) == sender_user_id:
				matches_channel = True
			if not matches_channel:
				continue

			relevant_hits += 1
			event = h.get("_event", {})
			if _safe_int(event.get("notification_dismissed")) == 1:
				dismissed_hits += 1
			if _safe_int(event.get("message_reported")) == 1:
				reported_hits += 1

			h_tokens = _tokenize(_safe_str(h.get("message_text")))
			if text_tokens and h_tokens and len(text_tokens.intersection(h_tokens)) >= 2:
				similar_hits += 1

		if relevant_hits == 0:
			return 0.0

		dismiss_ratio = dismissed_hits / relevant_hits
		report_ratio = reported_hits / relevant_hits
		similar_ratio = similar_hits / relevant_hits

		score = 0.45 * dismiss_ratio + 0.35 * similar_ratio + 0.2 * report_ratio
		if message_type in {"promotion", "forward", "greeting"}:
			score += 0.12
		return clamp(score)

	def _select_evidence(self, row: Dict[str, str], predicted_type: str) -> List[str]:
		user_id = _safe_str(row.get("user_id"))
		history = self.history_by_user.get(user_id, [])
		if not history:
			return []

		text_tokens = _tokenize(_safe_str(row.get("message_text")))
		conv_type = _safe_str(row.get("conversation_type"))
		group_id = _safe_str(row.get("group_id"))
		business_id = _safe_str(row.get("business_id"))
		sender_user_id = _safe_str(row.get("sender_user_id"))

		scored: List[Tuple[float, str]] = []
		for h in history:
			score = 0.0
			if _safe_str(h.get("conversation_type")) == conv_type:
				score += 1.0
			if group_id and _safe_str(h.get("group_id")) == group_id:
				score += 2.0
			if business_id and _safe_str(h.get("business_id")) == business_id:
				score += 2.0
			if sender_user_id and _safe_str(h.get("sender_user_id")) == sender_user_id:
				score += 1.5
			if _safe_str(h.get("_derived_type")) == predicted_type:
				score += 2.0

			h_tokens = _tokenize(_safe_str(h.get("message_text")))
			if text_tokens and h_tokens:
				overlap = len(text_tokens.intersection(h_tokens))
				score += min(1.5, 0.3 * overlap)

			event = h.get("_event", {})
			if _safe_int(event.get("message_reported")) == 1 and predicted_type in {"scam", "spam"}:
				score += 1.5
			if _safe_int(event.get("message_replied")) == 1 and predicted_type in {"urgent", "event", "personal", "payment"}:
				score += 0.8
			if _safe_int(event.get("notification_dismissed")) == 1 and predicted_type in {"promotion", "forward"}:
				score += 0.8

			msg_id = _safe_str(h.get("message_id"))
			if msg_id:
				scored.append((score, msg_id))

		scored.sort(key=lambda x: x[0], reverse=True)
		picked = [msg_id for score, msg_id in scored if score >= 2.8][:3]
		return picked

	def _compose_reason(
		self,
		action: str,
		message_type: str,
		row: Dict[str, str],
		risk: float,
		urgency: float,
		utility: float,
		repetition: float,
		has_evidence: bool,
		in_dnd: bool,
	) -> str:
		conv_type = _safe_str(row.get("conversation_type")).lower()

		if action == "mute" and message_type in {"scam", "spam"}:
			return "Suspicious scam-like patterns and risk signals indicate this should be muted for safety."
		if action == "mute" and message_type == "promotion":
			return "This appears promotional and low-value for the user based on prior engagement patterns."
		if action == "mute" and repetition >= 0.65:
			return "Repeated low-value patterns for this user suggest muting to reduce notification noise."
		if action == "notify" and message_type in {"urgent", "payment", "event"}:
			return "This is time-sensitive and relevant, so interrupting now is likely useful for the user."
		if action == "notify" and conv_type == "personal":
			return "A direct personal message with good utility should be surfaced immediately."
		if action == "digest" and in_dnd:
			return "The message appears useful but not critical enough to bypass the user's quiet hours."
		if action == "digest" and has_evidence:
			return "Similar historical messages suggest this is relevant but can be reviewed later in a digest."

		if risk >= 0.65:
			return "Risk indicators are elevated, so muting avoids unnecessary or unsafe interruptions."
		if repetition >= 0.6 and urgency < 0.55:
			return "Similar messages were frequently ignored, so this is better handled without immediate interruption."
		if urgency >= 0.65 and utility >= 0.5:
			return "Urgency and user relevance are high, so immediate notification is appropriate."
		return "The message has moderate relevance and is better suited for batched review."

	def _decide(self, row: Dict[str, str]) -> SignalBundle:
		row_ctx = self._enrich_row_with_media_text(row)
		user_id = _safe_str(row_ctx.get("user_id"))
		behavior = self.user_behavior.get(user_id, UserBehavior())
		created_at = _parse_dt(row_ctx.get("created_at"))
		in_dnd = _within_dnd(created_at, behavior.dnd_window)

		message_type = self._classify_message_type(row_ctx)
		risk = self._risk_score(row_ctx, message_type)
		urgency = self._urgency_score(row_ctx, message_type)
		utility = self._utility_score(row_ctx, message_type)
		repetition = self._repetition_score(row_ctx, message_type)
		forwarded_count = _safe_int(row_ctx.get("forwarded_count"))

		group_id = _safe_str(row_ctx.get("group_id"))
		conv_type = _safe_str(row_ctx.get("conversation_type")).lower()
		group_muted = False
		group_type = ""
		sender_role = ""
		if group_id:
			gm = self.group_member_lookup.get((group_id, user_id), {})
			group_muted = _safe_int(gm.get("group_muted_by_user")) == 1
			group_type = _safe_str(self.groups_by_id.get(group_id, {}).get("group_type")).lower()
			sender_user_id = _safe_str(row_ctx.get("sender_user_id"))
			sender_role = _safe_str(self.group_member_lookup.get((group_id, sender_user_id), {}).get("role")).lower()

		action = "digest"
		if risk >= 0.72 or message_type in {"scam", "spam"}:
			action = "mute"
		elif message_type == "greeting" and (group_muted or forwarded_count >= 4):
			action = "mute"
		elif message_type == "promotion" and utility < 0.35:
			action = "mute"
		elif message_type == "forward" and (forwarded_count >= 10 or utility < 0.4):
			action = "mute"
		elif repetition >= 0.72 and urgency < 0.6 and message_type not in {"urgent", "payment"}:
			action = "mute"
		elif group_muted and message_type in LOW_VALUE_MUTE_TYPES:
			action = "mute"
		elif conv_type == "business" and message_type == "business_update" and urgency >= 0.55 and utility >= 0.45 and risk < 0.5:
			action = "notify"
		elif conv_type == "business" and message_type == "event" and utility >= 0.45 and risk < 0.5:
			action = "notify"
		elif conv_type == "group" and message_type == "event" and group_type == "school_group" and urgency >= 0.45 and risk < 0.6:
			action = "notify"
		elif conv_type == "group" and message_type == "urgent" and group_type in NOTIFY_PRIORITY_GROUP_TYPES and urgency >= 0.6 and risk < 0.6:
			action = "notify"
		elif self._should_notify_direct_group_mention(row_ctx, message_type, risk):
			action = "notify"
		elif self._should_notify_group_voice(row_ctx, message_type, group_muted, sender_role, risk):
			action = "notify"
		elif in_dnd and urgency < 0.8:
			action = "digest"
		elif repetition >= 0.58 and urgency < 0.65 and risk < 0.65:
			action = "digest"
		elif urgency >= 0.7 and utility >= 0.45 and risk < 0.55:
			action = "notify"
		elif conv_type == "personal" and utility >= 0.55 and risk < 0.55 and urgency >= 0.3:
			action = "notify"
		elif group_muted and urgency < 0.85:
			action = "digest"

		if action == "mute" and message_type == "unknown":
			message_type = "spam"

		evidence = self._select_evidence(row_ctx, message_type)

		confidence = 0.58
		if action == "mute" and message_type in {"scam", "spam"}:
			confidence = 0.9
		elif action == "notify" and message_type in {"urgent", "payment", "event"}:
			confidence = 0.84
		elif action == "notify":
			confidence = 0.73
		elif action == "mute":
			confidence = 0.78
		else:
			confidence = 0.66

		# Confidence softening avoids overconfidence on sparse or ambiguous signals.
		if not _safe_str(row.get("message_text")) and _safe_str(row_ctx.get("media_type")) in {"image", "voice"}:
			confidence -= 0.08
		if in_dnd and action == "digest":
			confidence += 0.04
		if evidence:
			confidence += min(0.08, 0.03 * len(evidence))
		# Blend score signals into calibrated confidence with small linear nudges.
		confidence += 0.06 * (urgency - 0.5)
		confidence += 0.06 * (utility - 0.5)
		confidence += 0.05 * (repetition - 0.5) * (1 if action in {"mute", "digest"} else -1)
		confidence += 0.04 * (risk - 0.5) * (1 if action == "mute" else -1)
		confidence = clamp(confidence)

		reason = self._compose_reason(
			action=action,
			message_type=message_type,
			row=row_ctx,
			risk=risk,
			urgency=urgency,
			utility=utility,
			repetition=repetition,
			has_evidence=bool(evidence),
			in_dnd=in_dnd,
		)

		return SignalBundle(
			action=action,
			message_type=message_type,
			risk_score=risk,
			urgency_score=urgency,
			utility_score=utility,
			repetition_score=repetition,
			confidence=confidence,
			reason=reason,
			evidence_ids=evidence,
		)

	def predict(self) -> List[Dict[str, str]]:
		predictions: List[Dict[str, str]] = []
		seen_ids = set()

		for row in self.messages:
			message_id = _safe_str(row.get("message_id"))
			if not message_id:
				continue
			if message_id in seen_ids:
				raise ValueError(f"Duplicate message_id in messages.csv: {message_id}")
			seen_ids.add(message_id)

			signals = self._decide(row)
			action = signals.action
			message_type = self._finalize_type(signals.message_type)

			predictions.append(
				{
					"message_id": message_id,
					"action": action,
					"message_type": message_type,
					"reason": signals.reason,
					"confidence": f"{signals.confidence:.2f}",
					"evidence_message_ids": ";".join(signals.evidence_ids) if signals.evidence_ids else "none",
				}
			)

		self._validate_predictions(predictions)
		return predictions

	@staticmethod
	def _finalize_type(message_type: str) -> str:
		if message_type in ALLOWED_MESSAGE_TYPES:
			return message_type
		return "unknown"

	def _validate_predictions(self, predictions: List[Dict[str, str]]) -> None:
		input_ids = [_safe_str(row.get("message_id")) for row in self.messages if _safe_str(row.get("message_id"))]
		pred_ids = [_safe_str(row.get("message_id")) for row in predictions]

		if len(input_ids) != len(predictions):
			raise ValueError(
				f"Prediction row count mismatch: expected {len(input_ids)}, got {len(predictions)}"
			)
		if len(set(pred_ids)) != len(pred_ids):
			raise ValueError("Predictions contain duplicate message_id values")

		missing = set(input_ids) - set(pred_ids)
		extra = set(pred_ids) - set(input_ids)
		if missing:
			raise ValueError(f"Predictions missing message_ids: {sorted(missing)[:5]}")
		if extra:
			raise ValueError(f"Predictions contain unknown message_ids: {sorted(extra)[:5]}")

		for row in predictions:
			action = _safe_str(row.get("action"))
			msg_type = _safe_str(row.get("message_type"))
			reason = _safe_str(row.get("reason"))
			conf_raw = _safe_str(row.get("confidence"))
			evidence = _safe_str(row.get("evidence_message_ids"))

			if action not in ALLOWED_ACTIONS:
				raise ValueError(f"Invalid action '{action}' for message_id={row.get('message_id')}")
			if msg_type not in ALLOWED_MESSAGE_TYPES:
				raise ValueError(
					f"Invalid message_type '{msg_type}' for message_id={row.get('message_id')}"
				)
			if not reason:
				raise ValueError(f"Empty reason for message_id={row.get('message_id')}")
			conf_val = _safe_float(conf_raw, default=-1.0)
			if math.isnan(conf_val) or conf_val < 0 or conf_val > 1:
				raise ValueError(
					f"Invalid confidence '{conf_raw}' for message_id={row.get('message_id')}"
				)
			if not evidence:
				raise ValueError(f"Empty evidence_message_ids for message_id={row.get('message_id')}")


def find_dataset_dir(cli_value: Optional[str]) -> Path:
	if cli_value:
		path = Path(cli_value).expanduser().resolve()
		if not path.exists():
			raise FileNotFoundError(f"Dataset directory not found: {path}")
		return path

	cwd = Path.cwd().resolve()
	candidates = [cwd / "dataset", cwd.parent / "dataset"]
	for candidate in candidates:
		if (candidate / "messages.csv").exists():
			return candidate
	raise FileNotFoundError(
		"Could not locate dataset directory. Use --dataset-dir to provide the path explicitly."
	)


def write_output(path: Path, predictions: Iterable[Dict[str, str]]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
		writer.writeheader()
		for row in predictions:
			writer.writerow({col: row.get(col, "") for col in OUTPUT_COLUMNS})


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Generate output.csv predictions for HackerRank Orchestrate.")
	parser.add_argument(
		"--dataset-dir",
		default=None,
		help="Path to dataset directory containing messages.csv and related context files.",
	)
	parser.add_argument(
		"--input-file",
		default="messages.csv",
		help="Input message CSV file inside dataset-dir (default: messages.csv)",
	)
	parser.add_argument(
		"--output-file",
		default=None,
		help="Path to write output CSV. Defaults to <dataset-dir>/output.csv",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	dataset_dir = find_dataset_dir(args.dataset_dir)
	output_file = Path(args.output_file).expanduser().resolve() if args.output_file else dataset_dir / "output.csv"

	router = Router(dataset_dir, input_file=args.input_file)
	predictions = router.predict()
	write_output(output_file, predictions)

	print(f"Generated {len(predictions)} predictions -> {output_file}")


if __name__ == "__main__":
	main()
