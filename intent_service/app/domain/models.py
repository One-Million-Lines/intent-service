"""Domain models for intents."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


STATUS_ACTIVE = "active"
STATUS_INACTIVE = "inactive"
VALID_STATUSES = {STATUS_ACTIVE, STATUS_INACTIVE}


class IntentRecord(BaseModel):
    """An intent loaded from CSV (no embedding yet)."""

    id: str
    intent_text: str
    group_intent: str
    action_name: str
    status: str = STATUS_ACTIVE
    metadata: dict[str, Any] = Field(default_factory=dict)


class EmbeddedIntentRecord(IntentRecord):
    """An intent with its embedding."""

    embedding: list[float]


class IntentMatch(BaseModel):
    """A search hit."""

    id: str
    intent_text: str
    group_intent: str
    action_name: str
    score: float
    status: str = STATUS_ACTIVE
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestionError(BaseModel):
    row: int
    error: str


class IngestionReport(BaseModel):
    status: str
    rows_read: int
    rows_valid: int
    rows_invalid: int
    inserted: int
    errors: list[IngestionError] = Field(default_factory=list)


class SyncReport(BaseModel):
    """Result of syncing a directory of CSV files against a vector store."""

    status: str
    files_processed: int
    rows_read: int
    rows_valid: int
    rows_invalid: int
    upserted: int
    deleted: int
    deleted_ids: list[str] = Field(default_factory=list)
    errors: list[IngestionError] = Field(default_factory=list)
