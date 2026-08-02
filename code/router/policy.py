"""Configurable, deterministic, personalized routing policy.

`evaluate_context` is the single public evaluator API for this task: it
takes an already-assembled `router.context.AssembledContext` (and an
optional `Policy`) and returns the existing, unmodified
`router.models.InternalAssessment` -- never a submission row, never CLI
output, never anything provider-specific.

The policy itself is a small, typed, documented structure with two parts:

- `DefaultRules`: the built-in default action for each named policy
  decision point (scam/spam handling, genuine urgency, muted groups, DND,
  promotion consent, trusted business updates, and the general baseline).
  Every field is itself one of the allowed routing actions, validated at
  construction time.
- `user_overrides`: an optional, explicit per-user mapping from an internal
  classification `topic` (see `router.classification.ClassificationSignals`)
  to an allowed action, letting one user's e.g. `sports_social` chatter be
  `notify`-worthy while another user's identical topic stays `digest`.
  Overrides only ever change *which allowed action* is chosen -- never the
  output `message_type`, and never the hard safety rules for scam/spam or
  genuine urgency below.

`load_policy_mapping` is the safe, stdlib-only loading seam a future CLI
`--policy-file` flag can build on: it accepts a plain nested
mapping/JSON-shaped structure (e.g. the result of `json.load`), validates
every key and value strictly, and raises `PolicyError` with a clear message
for anything unrecognized -- it never silently ignores or coerces an
invalid override. No CLI flag or file I/O is added in this module; a
caller (a future `main.py`) is expected to read/parse a file and hand the
resulting mapping to `load_policy_mapping`.

Rule ordering (documented, evaluated in this fixed order for every message):

1. Classify signals (`router.classification.classify_signals`): domain,
   topic, risk, trust, relevance, urgency, action_required, and whether a
   media reference exists.
2. Select the output `message_type` from the topic (never a raw topic
   string that isn't already an allowed message type; scam/spam is decided
   by business trust signals plus reported-history evidence).
3. Hard safety rules, never overridable by policy or personalization:
   - `scam`/`spam` message types always resolve to
     `policy.default.scam_spam_action` (default `mute`).
   - `urgent` message type always resolves to
     `policy.default.urgent_action` (default `notify`) -- this is the
     "genuine high urgency is never blindly overridden by mute/DND"
     guarantee.
4. Personalization: if the acting user has a `UserOverride` naming this
   message's topic, that override's action is used as-is.
5. Otherwise, deterministic contextual modifiers, in order:
   - promotion topic: `promotion_opted_in_action` if the user's business
     relationship allows promotions, else `promotion_opted_out_action`;
   - trusted verified business payment/business_update:
     `trusted_business_action`;
   - the user has muted this message's group: `muted_group_action`;
   - the user's DND window is configured: `dnd_action`;
   - otherwise: `baseline_action`.

Deterministic and stdlib-only: no wall-clock time, randomness, network,
ML/LLM, or third-party provider SDK is used anywhere in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Mapping

from router.classification import ALLOWED_TOPICS, ClassificationSignals, classify_signals
from router.context import AssembledContext
from router.models import ALLOWED_ACTIONS, ALLOWED_MESSAGE_TYPES, InternalAssessment

_NO_EVIDENCE = "none"


class PolicyError(ValueError):
    """Raised when a policy mapping (e.g. loaded from a future CLI
    `--policy-file`) contains an unrecognized key or an action value that
    is not one of `router.models.ALLOWED_ACTIONS`."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PolicyError(message)


@dataclass(frozen=True)
class DefaultRules:
    """The built-in default action for each named policy decision point.
    Every field must be one of `router.models.ALLOWED_ACTIONS`; this is
    validated at construction time so an invalid default can never be
    silently used."""

    scam_spam_action: str = "mute"
    urgent_action: str = "notify"
    muted_group_action: str = "mute"
    dnd_action: str = "digest"
    promotion_opted_in_action: str = "digest"
    promotion_opted_out_action: str = "mute"
    trusted_business_action: str = "notify"
    baseline_action: str = "notify"

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            _require(
                value in ALLOWED_ACTIONS,
                f"DefaultRules.{f.name} must be one of {sorted(ALLOWED_ACTIONS)}, got {value!r}",
            )


@dataclass(frozen=True)
class UserOverride:
    """One user's explicit personalization: a mapping from internal
    classification topic (see `router.classification`) to the allowed
    action that user's policy prefers for that topic. Never affects the
    output `message_type`."""

    topics: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for topic, action in self.topics.items():
            _require(
                topic in ALLOWED_TOPICS,
                f"UserOverride topic key {topic!r} is not a recognized "
                f"classification topic; expected one of {sorted(ALLOWED_TOPICS)}",
            )
            _require(
                action in ALLOWED_ACTIONS,
                f"UserOverride topic {topic!r} action must be one of "
                f"{sorted(ALLOWED_ACTIONS)}, got {action!r}",
            )


@dataclass(frozen=True)
class Policy:
    """A complete, immutable policy: the built-in default rules plus zero
    or more explicit per-user overrides, keyed by `user_id`."""

    default: DefaultRules = field(default_factory=DefaultRules)
    user_overrides: Mapping[str, UserOverride] = field(default_factory=dict)


DEFAULT_POLICY = Policy()


# ---------------------------------------------------------------------------
# Topic -> output message_type mapping
# ---------------------------------------------------------------------------

# Topics that map directly onto an already-allowed message_type. Deliberately
# excludes "scam_pattern" (decided by business-trust signals below) and
# "general" (falls back to a domain-based default).
_TOPIC_TO_MESSAGE_TYPE: Mapping[str, str] = {
    "urgent": "urgent",
    "payment": "payment",
    "promotion": "promotion",
    "business_update": "business_update",
    "forward": "forward",
    "event": "event",
    "greeting": "greeting",
    "sports_social": "personal",
}


def _message_type_for(signals: ClassificationSignals, context: AssembledContext) -> str:
    if signals.topic == "scam_pattern":
        high_risk_business = (
            context.business is not None
            and not context.business.verified
            and context.business.domain_mismatch
        )
        return "scam" if high_risk_business else "spam"

    mapped = _TOPIC_TO_MESSAGE_TYPE.get(signals.topic)
    if mapped is not None:
        return mapped

    # "general" (or any other unmapped topic): fall back on domain.
    if signals.domain in {"personal", "group"}:
        return "personal"
    if signals.domain == "business":
        return "business_update"
    return "unknown"


def _action_for(
    signals: ClassificationSignals,
    context: AssembledContext,
    policy: Policy,
    message_type: str,
) -> str:
    # Hard safety rules: never overridable by policy/personalization.
    if message_type in {"scam", "spam"}:
        return policy.default.scam_spam_action
    if message_type == "urgent":
        return policy.default.urgent_action

    # Explicit per-user personalization for this topic.
    override = policy.user_overrides.get(context.user_id)
    if override is not None and signals.topic in override.topics:
        return override.topics[signals.topic]

    if signals.topic == "promotion":
        opted_in = context.relationship is not None and context.relationship.allows_promotions
        return (
            policy.default.promotion_opted_in_action
            if opted_in
            else policy.default.promotion_opted_out_action
        )

    if (
        message_type in {"payment", "business_update"}
        and context.business is not None
        and context.business.verified
    ):
        return policy.default.trusted_business_action

    if context.group is not None and context.group.muted_by_user:
        return policy.default.muted_group_action

    if context.user_dnd_window:
        return policy.default.dnd_action

    return policy.default.baseline_action


def _compute_confidence(signals: ClassificationSignals) -> float:
    """A small, deterministic, documented confidence score: higher trust
    and relevance raise confidence, higher risk lowers it. Always clipped
    to the required `[0, 1]` inclusive range."""
    raw = 0.4 + (0.3 * signals.trust) - (0.3 * signals.risk) + (0.2 * signals.relevance)
    return round(max(0.0, min(1.0, raw)), 3)


def _build_rationale(
    signals: ClassificationSignals,
    context: AssembledContext,
    message_type: str,
    media_type: str | None,
) -> str:
    """Build a concise, evidence-only rationale: cites only material,
    already-typed signals (never raw historical message text, never
    invented media/OCR/ASR insight)."""
    parts: list[str] = [f"classified as {message_type} (topic={signals.topic}, domain={signals.domain})"]

    if context.business is not None:
        parts.append(
            f"business verified={context.business.verified}, "
            f"domain_mismatch={context.business.domain_mismatch}"
        )
    if context.relationship is not None:
        parts.append(
            f"promotion consent allows_promotions={context.relationship.allows_promotions}, "
            f"recent_activity={context.relationship.is_recent}"
        )
    if any(signal.reported for signal in context.evidence):
        parts.append("prior history includes a reported message")
    if context.group is not None and context.group.muted_by_user:
        parts.append("user has muted this group")
    if context.user_dnd_window:
        parts.append("message falls within the user's configured do-not-disturb window")
    if signals.urgency >= 0.7:
        parts.append("urgent-language indicators present")
    if media_type is not None:
        parts.append(
            f"a {media_type} reference exists; media content evaluation is deferred "
            "because no content-understanding provider is configured in this phase"
        )

    return "; ".join(parts) + "."


def evaluate_context(
    context: AssembledContext,
    policy: Policy | None = None,
    media_type: str | None = None,
    media_id: str | None = None,
) -> InternalAssessment:
    """Deterministically evaluate one assembled message context and return
    the existing typed `router.models.InternalAssessment`.

    `policy` defaults to `DEFAULT_POLICY` when omitted. `media_type`/
    `media_id` are optional explicit hints that a media reference exists
    for this message (see `router.classification.classify_signals`); this
    function never infers or fabricates media content from them.

    Pure and deterministic: no wall-clock time, randomness, network,
    ML/LLM, or provider SDK call is made. No output/CLI/submission
    behavior lives here -- only the internal assessment is produced.
    """
    active_policy = policy if policy is not None else DEFAULT_POLICY

    signals = classify_signals(context, media_type=media_type, media_id=media_id)
    message_type = _message_type_for(signals, context)
    action = _action_for(signals, context, active_policy, message_type)
    confidence = _compute_confidence(signals)
    rationale = _build_rationale(signals, context, message_type, media_type)

    assert action in ALLOWED_ACTIONS
    assert message_type in ALLOWED_MESSAGE_TYPES

    return InternalAssessment(
        action=action,
        message_type=message_type,
        confidence=confidence,
        rationale=rationale,
        evidence_message_ids=context.evidence_message_ids or _NO_EVIDENCE,
    )


# ---------------------------------------------------------------------------
# Safe mapping/file-loading seam (no CLI flag added in this task)
# ---------------------------------------------------------------------------

_DEFAULT_RULE_FIELD_NAMES = frozenset(f.name for f in fields(DefaultRules))
_ALLOWED_TOP_LEVEL_KEYS = frozenset({"default", "user_overrides"})
_ALLOWED_USER_OVERRIDE_KEYS = frozenset({"topics"})


def _parse_default_rules(raw: object) -> DefaultRules:
    _require(isinstance(raw, Mapping), f"policy 'default' must be a mapping, got {type(raw).__name__}")
    unknown_keys = set(raw) - _DEFAULT_RULE_FIELD_NAMES
    _require(
        not unknown_keys,
        f"policy 'default' has unrecognized key(s) {sorted(unknown_keys)}; "
        f"expected a subset of {sorted(_DEFAULT_RULE_FIELD_NAMES)}",
    )
    kwargs: dict[str, str] = {}
    for key, value in raw.items():
        _require(
            value in ALLOWED_ACTIONS,
            f"policy 'default.{key}' must be one of {sorted(ALLOWED_ACTIONS)}, got {value!r}",
        )
        kwargs[key] = value
    return DefaultRules(**kwargs)


def _parse_user_overrides(raw: object) -> dict[str, UserOverride]:
    _require(
        isinstance(raw, Mapping),
        f"policy 'user_overrides' must be a mapping, got {type(raw).__name__}",
    )
    result: dict[str, UserOverride] = {}
    for user_id, override_raw in raw.items():
        _require(
            isinstance(override_raw, Mapping),
            f"policy 'user_overrides.{user_id}' must be a mapping, got {type(override_raw).__name__}",
        )
        unknown_keys = set(override_raw) - _ALLOWED_USER_OVERRIDE_KEYS
        _require(
            not unknown_keys,
            f"policy 'user_overrides.{user_id}' has unrecognized key(s) {sorted(unknown_keys)}; "
            f"expected a subset of {sorted(_ALLOWED_USER_OVERRIDE_KEYS)}",
        )
        topics_raw = override_raw.get("topics", {})
        _require(
            isinstance(topics_raw, Mapping),
            f"policy 'user_overrides.{user_id}.topics' must be a mapping, "
            f"got {type(topics_raw).__name__}",
        )
        topics: dict[str, str] = {}
        for topic, action in topics_raw.items():
            _require(
                topic in ALLOWED_TOPICS,
                f"policy 'user_overrides.{user_id}.topics' has unrecognized topic "
                f"key {topic!r}; expected one of {sorted(ALLOWED_TOPICS)}",
            )
            _require(
                action in ALLOWED_ACTIONS,
                f"policy 'user_overrides.{user_id}.topics.{topic}' must be one of "
                f"{sorted(ALLOWED_ACTIONS)}, got {action!r}",
            )
            topics[str(topic)] = action
        result[str(user_id)] = UserOverride(topics=topics)
    return result


def load_policy_mapping(mapping: object) -> Policy:
    """Safely build a validated `Policy` from a plain nested mapping (e.g.
    the result of `json.load` on a future `--policy-file`). Never performs
    file I/O itself -- a caller reads/parses the file and passes the
    resulting mapping here.

    Raises `PolicyError` for: non-mapping input, any unrecognized
    top-level/default/override key, or any action value that is not one of
    `router.models.ALLOWED_ACTIONS`. Never silently ignores or coerces an
    invalid value.
    """
    _require(isinstance(mapping, Mapping), f"policy must be a mapping, got {type(mapping).__name__}")
    unknown_keys = set(mapping) - _ALLOWED_TOP_LEVEL_KEYS
    _require(
        not unknown_keys,
        f"policy has unrecognized top-level key(s) {sorted(unknown_keys)}; "
        f"expected a subset of {sorted(_ALLOWED_TOP_LEVEL_KEYS)}",
    )

    default = _parse_default_rules(mapping["default"]) if "default" in mapping else DefaultRules()
    user_overrides = (
        _parse_user_overrides(mapping["user_overrides"]) if "user_overrides" in mapping else {}
    )
    return Policy(default=default, user_overrides=user_overrides)
