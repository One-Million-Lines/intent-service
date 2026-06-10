"""API request/response models."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ..domain.models import IntentMatch


class HealthResponse(BaseModel):
    status: str
    embedding_provider: str
    vector_store: str


class SearchRequest(BaseModel):
    text: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1)
    filters: dict[str, Any] | None = None


class SearchResponse(BaseModel):
    query: str
    top_k: int
    matches: list[IntentMatch]


class IngestRequest(BaseModel):
    file_path: str = Field(..., min_length=1)
    strict: bool = False
    replace_existing: bool = False
