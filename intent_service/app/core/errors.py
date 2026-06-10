"""Application-level exceptions and structured error payloads."""
from __future__ import annotations

from typing import Any


class IntentServiceError(Exception):
    code: str = "INTERNAL_ERROR"
    http_status: int = 500

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message, "details": self.details}}


class InvalidRequestError(IntentServiceError):
    code = "INVALID_REQUEST"
    http_status = 400


class ConfigError(IntentServiceError):
    code = "CONFIG_ERROR"
    http_status = 500


class EmbeddingProviderError(IntentServiceError):
    code = "EMBEDDING_PROVIDER_ERROR"
    http_status = 502


class VectorStoreError(IntentServiceError):
    code = "VECTOR_STORE_ERROR"
    http_status = 502


class CsvValidationError(IntentServiceError):
    code = "CSV_VALIDATION_ERROR"
    http_status = 400
