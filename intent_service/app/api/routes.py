"""HTTP routes."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from ..core.errors import InvalidRequestError
from .deps import Container, get_container
from .schemas import (
    HealthResponse,
    IngestRequest,
    SearchRequest,
    SearchResponse,
)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(container: Container = Depends(get_container)) -> HealthResponse:
    status = "ok" if container.store.health_check() else "degraded"
    return HealthResponse(
        status=status,
        embedding_provider=container.embedder.name,
        vector_store=container.store.name,
    )


@router.post("/v1/intents/search", response_model=SearchResponse)
def search_intents(
    body: SearchRequest, container: Container = Depends(get_container)
) -> SearchResponse:
    if not body.text.strip():
        raise InvalidRequestError("Field 'text' must not be empty.")
    k = body.top_k or container.settings.top_k_default
    if k > container.settings.top_k_max:
        raise InvalidRequestError(
            f"top_k exceeds max ({container.settings.top_k_max}).",
            details={"top_k_max": container.settings.top_k_max},
        )
    matches = container.search.search(body.text, top_k=k, filters=body.filters)
    return SearchResponse(query=body.text, top_k=k, matches=matches)


@router.post("/v1/intents/ingest")
def ingest_intents(
    body: IngestRequest, container: Container = Depends(get_container)
):
    report = container.ingestion.ingest_csv(
        file_path=body.file_path,
        strict=body.strict,
        replace_existing=body.replace_existing,
    )
    return report
