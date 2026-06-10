"""Ingestion service: CSV → embeddings → vector store."""
from __future__ import annotations

import logging
from pathlib import Path

from ..core.logging import log_event
from ..domain.models import (
    EmbeddedIntentRecord,
    IngestionError,
    IngestionReport,
    IntentRecord,
    SyncReport,
)
from ..embeddings.base import BaseEmbeddingProvider
from ..ingestion.csv_loader import CsvIntentLoader
from ..storage.base import BaseVectorStore


logger = logging.getLogger(__name__)


class IntentIngestionService:
    def __init__(
        self,
        loader: CsvIntentLoader,
        embedder: BaseEmbeddingProvider,
        store: BaseVectorStore,
        batch_size: int = 100,
    ) -> None:
        self._loader = loader
        self._embedder = embedder
        self._store = store
        self._batch_size = max(1, batch_size)

    def ingest_csv(
        self,
        file_path: str,
        strict: bool = False,
        replace_existing: bool = False,
    ) -> IngestionReport:
        records, errors = self._loader.load(file_path, strict=strict)
        rows_read = len(records) + len(errors)
        if replace_existing:
            self._store.delete_collection()

        inserted = self._embed_and_upsert(records)
        report = IngestionReport(
            status="success",
            rows_read=rows_read,
            rows_valid=len(records),
            rows_invalid=len(errors),
            inserted=inserted,
            errors=[IngestionError(row=r, error=m) for r, m in errors],
        )
        log_event(
            logger,
            "intent_ingest",
            file=file_path,
            rows_read=rows_read,
            rows_valid=len(records),
            rows_invalid=len(errors),
            inserted=inserted,
        )
        return report

    def _embed_and_upsert(self, records: list[IntentRecord]) -> int:
        inserted = 0
        for i in range(0, len(records), self._batch_size):
            batch = records[i : i + self._batch_size]
            vectors = self._embedder.embed_texts([r.intent_text for r in batch])
            embedded = [
                EmbeddedIntentRecord(**r.model_dump(), embedding=v)
                for r, v in zip(batch, vectors)
            ]
            self._store.upsert(embedded)
            inserted += len(embedded)
        return inserted

    def sync_directory(
        self,
        directory: str,
        strict: bool = False,
        pattern: str = "*.csv",
    ) -> SyncReport:
        """Sync the vector store to match the CSV files on disk.

        Behavior:
          * Read every CSV in `directory` matching `pattern`.
          * Upsert all rows with status=active.
          * Delete from the store any rows that are either:
              - present in CSVs with status=inactive, OR
              - not present in ANY CSV (orphaned).
        """
        dir_path = Path(directory)
        if not dir_path.is_dir():
            raise FileNotFoundError(f"Not a directory: {directory}")

        files = sorted(dir_path.glob(pattern))
        active_records: list[IntentRecord] = []
        inactive_ids: set[str] = set()
        all_seen_ids: set[str] = set()
        rows_read = 0
        rows_valid = 0
        rows_invalid = 0
        all_errors: list[IngestionError] = []

        for f in files:
            records, errors = self._loader.load(f, strict=strict)
            rows_read += len(records) + len(errors)
            rows_valid += len(records)
            rows_invalid += len(errors)
            for r in records:
                all_seen_ids.add(r.id)
                if r.status == "active":
                    active_records.append(r)
                else:
                    inactive_ids.add(r.id)
            for row_num, msg in errors:
                all_errors.append(IngestionError(row=row_num, error=f"{f.name}:{row_num} {msg}"))

        # Resolve cross-file conflicts: if a row is marked inactive anywhere,
        # treat it as inactive (drop from active set).
        active_records = [r for r in active_records if r.id not in inactive_ids]

        existing = set(self._store.list_ids())
        orphan_ids = existing - all_seen_ids
        to_delete = orphan_ids | (inactive_ids & existing)
        deleted = self._store.delete(sorted(to_delete)) if to_delete else 0
        upserted = self._embed_and_upsert(active_records)

        report = SyncReport(
            status="success",
            files_processed=len(files),
            rows_read=rows_read,
            rows_valid=rows_valid,
            rows_invalid=rows_invalid,
            upserted=upserted,
            deleted=deleted,
            deleted_ids=sorted(to_delete),
            errors=all_errors,
        )
        log_event(
            logger,
            "intent_sync",
            directory=str(directory),
            files=len(files),
            upserted=upserted,
            deleted=deleted,
            rows_invalid=rows_invalid,
        )
        return report
