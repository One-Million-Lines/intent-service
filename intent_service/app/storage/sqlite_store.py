"""SQLite vector store using the sqlite-vec extension.

Schema:
  - intents: regular table with metadata + status (source of truth)
  - vec_intents: vec0 virtual table holding embeddings, keyed by rowid

We keep them in sync. We search vec_intents for nearest neighbors, then JOIN
intents to apply structured filters and return full records.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from ..core.errors import ConfigError, VectorStoreError
from ..domain.models import EmbeddedIntentRecord, IntentMatch
from .base import BaseVectorStore


class SqliteVecStore(BaseVectorStore):
    name = "sqlite"

    def __init__(self, path: str, dimension: int, collection_name: str = "intents") -> None:
        try:
            import sqlite_vec  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ConfigError(
                "sqlite-vec not installed. Install with: pip install intent-service[sqlite]"
            ) from e
        self._sqlite_vec = sqlite_vec
        self._dimension = dimension
        self._collection_name = collection_name
        self._table = collection_name
        self._vec_table = f"vec_{collection_name}"

        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._conn = self._connect()
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, check_same_thread=False)
        conn.enable_load_extension(True)
        try:
            self._sqlite_vec.load(conn)
        except Exception as e:  # pragma: no cover
            raise ConfigError(f"Failed to load sqlite-vec extension: {e}") from e
        conn.enable_load_extension(False)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        try:
            cur = self._conn.cursor()
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._table} (
                    id TEXT PRIMARY KEY,
                    intent_text TEXT NOT NULL,
                    group_intent TEXT NOT NULL,
                    action_name TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    metadata TEXT NOT NULL DEFAULT '{{}}'
                )
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{self._table}_status "
                f"ON {self._table}(status)"
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{self._table}_group "
                f"ON {self._table}(group_intent)"
            )
            cur.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS {self._vec_table} "
                f"USING vec0(embedding float[{self._dimension}])"
            )
            self._conn.commit()
        except Exception as e:
            raise VectorStoreError(f"SQLite schema creation failed: {e}") from e

    def _rowid_for(self, intent_id: str) -> int | None:
        row = self._conn.execute(
            f"SELECT rowid FROM {self._table} WHERE id = ?", (intent_id,)
        ).fetchone()
        return row["rowid"] if row else None

    def upsert(self, records: list[EmbeddedIntentRecord]) -> None:
        if not records:
            return
        try:
            cur = self._conn.cursor()
            for r in records:
                cur.execute(
                    f"""
                    INSERT INTO {self._table}
                        (id, intent_text, group_intent, action_name, status, metadata)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        intent_text = excluded.intent_text,
                        group_intent = excluded.group_intent,
                        action_name = excluded.action_name,
                        status = excluded.status,
                        metadata = excluded.metadata
                    """,
                    (
                        r.id,
                        r.intent_text,
                        r.group_intent,
                        r.action_name,
                        r.status,
                        json.dumps(r.metadata or {}, ensure_ascii=False),
                    ),
                )
                rowid = self._rowid_for(r.id)
                if rowid is None:
                    continue
                emb_blob = self._sqlite_vec.serialize_float32(r.embedding)
                cur.execute(
                    f"DELETE FROM {self._vec_table} WHERE rowid = ?", (rowid,)
                )
                cur.execute(
                    f"INSERT INTO {self._vec_table}(rowid, embedding) VALUES (?, ?)",
                    (rowid, emb_blob),
                )
            self._conn.commit()
        except Exception as e:
            self._conn.rollback()
            raise VectorStoreError(f"SQLite upsert failed: {e}") from e

    def search(
        self,
        embedding: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[IntentMatch]:
        try:
            # KNN over vec table, oversample to allow post-filter
            oversample = max(top_k * 5, 25)
            cur = self._conn.cursor()
            cur.execute(
                f"""
                SELECT v.rowid AS rowid, v.distance AS distance,
                       i.id, i.intent_text, i.group_intent, i.action_name,
                       i.status, i.metadata
                FROM {self._vec_table} v
                JOIN {self._table} i ON i.rowid = v.rowid
                WHERE v.embedding MATCH ? AND k = ?
                ORDER BY v.distance
                """,
                (self._sqlite_vec.serialize_float32(embedding), oversample),
            )
            rows = cur.fetchall()
        except Exception as e:
            raise VectorStoreError(f"SQLite search failed: {e}") from e

        matches: list[IntentMatch] = []
        for row in rows:
            md = json.loads(row["metadata"] or "{}")
            if filters and not _matches_filters(row, md, filters):
                continue
            # vec0 returns L2 distance for float embeddings by default; not cosine.
            # Convert distance to a [0, 1] score (lower distance = higher score).
            distance = float(row["distance"])
            score = 1.0 / (1.0 + distance)
            matches.append(
                IntentMatch(
                    id=row["id"],
                    intent_text=row["intent_text"],
                    group_intent=row["group_intent"],
                    action_name=row["action_name"],
                    score=round(score, 6),
                    status=row["status"],
                    metadata=md,
                )
            )
            if len(matches) >= top_k:
                break
        return matches

    def delete(self, ids: list[str]) -> int:
        if not ids:
            return 0
        try:
            cur = self._conn.cursor()
            n = 0
            for _id in ids:
                rowid = self._rowid_for(_id)
                if rowid is None:
                    continue
                cur.execute(f"DELETE FROM {self._vec_table} WHERE rowid = ?", (rowid,))
                cur.execute(f"DELETE FROM {self._table} WHERE rowid = ?", (rowid,))
                n += 1
            self._conn.commit()
            return n
        except Exception as e:
            self._conn.rollback()
            raise VectorStoreError(f"SQLite delete failed: {e}") from e

    def list_ids(self) -> list[str]:
        try:
            rows = self._conn.execute(f"SELECT id FROM {self._table}").fetchall()
            return [r["id"] for r in rows]
        except Exception as e:
            raise VectorStoreError(f"SQLite list_ids failed: {e}") from e

    def delete_collection(self) -> None:
        try:
            cur = self._conn.cursor()
            cur.execute(f"DROP TABLE IF EXISTS {self._vec_table}")
            cur.execute(f"DROP TABLE IF EXISTS {self._table}")
            self._conn.commit()
            self._ensure_schema()
        except Exception as e:
            raise VectorStoreError(f"SQLite delete_collection failed: {e}") from e

    def health_check(self) -> bool:
        try:
            self._conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False


def _matches_filters(row, metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
    for k, v in filters.items():
        if k in ("status", "group_intent", "action_name", "intent_text", "id"):
            if str(row[k]) != str(v):
                return False
        else:
            if metadata.get(k) != v:
                return False
    return True
