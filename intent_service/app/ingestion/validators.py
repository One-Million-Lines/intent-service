"""CSV row validators and helpers."""
from __future__ import annotations

import hashlib
import re

REQUIRED_COLUMNS = ("intent_text", "group_intent", "action_name")
OPTIONAL_KNOWN_COLUMNS = ("status",)
RESERVED_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_KNOWN_COLUMNS
_WS_RE = re.compile(r"\s+")
_VALID_STATUSES = {"active", "inactive"}


def normalize_text(text: str) -> str:
    """Trim + collapse whitespace. Preserve casing & punctuation."""
    if text is None:
        return ""
    return _WS_RE.sub(" ", text).strip()


def normalize_status(value: str | None) -> str:
    """Normalize status, defaulting to 'active'."""
    v = normalize_text(value or "").lower()
    if not v:
        return "active"
    if v not in _VALID_STATUSES:
        raise ValueError(f"Invalid status '{value}', expected one of {sorted(_VALID_STATUSES)}")
    return v


def deterministic_id(intent_text: str, group_intent: str, action_name: str) -> str:
    """Stable SHA-256 hex id from the three required fields (normalized)."""
    raw = "||".join(
        (normalize_text(intent_text), normalize_text(group_intent), normalize_text(action_name))
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_row(row: dict[str, str]) -> list[str]:
    """Return a list of error messages. Empty list = valid."""
    errors: list[str] = []
    for col in REQUIRED_COLUMNS:
        if col not in row:
            errors.append(f"Missing column: {col}")
        elif not normalize_text(row.get(col) or ""):
            errors.append(f"Empty value for {col}")
    return errors
