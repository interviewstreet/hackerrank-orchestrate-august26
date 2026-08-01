"""Domain verification, look-alike, and URL-risk checks."""

from __future__ import annotations

import re

DOMAIN_PATTERN = re.compile(
    r"(?<![@\w])(?:https?://)?(?:www\.)?"
    r"([a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.[a-z]{2,24})",
    re.IGNORECASE,
)


def extract_domains(text: str) -> tuple[str, ...]:
    """Extract normalized domains while preserving stable encounter order."""
    normalized = (match.casefold().rstrip(".") for match in DOMAIN_PATTERN.findall(text))
    return tuple(dict.fromkeys(normalized))


def domain_matches(candidate: str, official: str) -> bool:
    """Accept the official domain and its subdomains only."""
    candidate = candidate.casefold().strip(".")
    official = official.casefold().strip(".")
    return bool(candidate and official) and (
        candidate == official or candidate.endswith(f".{official}")
    )
