"""Postgres + pgvector vector store.

On startup we ensure:
  - the `vector` extension is installed (CREATE EXTENSION IF NOT EXISTS vector)
  - the intents table exists with required columns + a vector(dim) column
  - an ivfflat or hnsw index on the embedding column (best-effort)

Filters are translated to simple equality WHERE clauses on top-level columns
or JSONB metadata keys.
"""
from __future__ import annotations

import json
from typing import Any

from ..core.errors import ConfigError, VectorStoreError
from ..domain.models import EmbeddedIntentRecord, IntentMatch
from .base import BaseVectorStore


_TOP_LEVEL = {"status", "group_intent", "action_name", "intent_text", "id"}


class PostgresPgvectorStore(BaseVectorStore):
    name = "postgres"

    def __init__(
        self,
        dsn: str,
        dimension: int,
        table: str = "intent_embeddings",
    ) -> None:
        try:
            import psycopg  # type: ignore
            from pgvector.psycopg import register_vector  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ConfigError(
                "psycopg/pgvector not installed. "
                "Install with: pip install intent-service[postgres]"
            ) from e
        self._psycopg = psycopg
        self._register_vector = register_vector
        self._dsn = dsn
        self._dimension = dimension
        self._table = table
        # Quote-protect the identifier minimally; we assume operator controls it.
        if not table.replace("_", "").isalnum():
            raise ConfigError(f"Invalid Postgres table name: {table}")
        self._conn = self._connect()
        self._ensure_schema()

    def _connect(self):
        try:
            conn = self._psycopg.connect(self._dsn, autocommit=True)
        except Exception as e:  # pragma: no cover
            raise VectorStoreError(f"Postgres connect failed: {e}") from e
        try:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            self._register_vector(conn)
        except Exception as e:  # pragma: no cover
            raise VectorStoreError(f"pgvector setup failed: {e}") from e
        return conn

    def _ensure_schema(self) -> None:
        try:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self._table} (
                        id TEXT PRIMARY KEY,
                        intent_text TEXT NOT NULL,
                        group_intent TEXT NOT NULL,
                        action_name TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'active',
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        embedding vector({self._dimension})
                    )
                    """
                )
                cur.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{self._table}_status "
                    f"ON {self._table}(status)"
                )
                # Best-effort approximate index; ignore failure (small datasets work fine without).
                try:
                    cur.execute(
                        f"CREATE INDEX IF NOT EXISTS idx_{self._table}_emb "
                        f"ON {self._table} USING hnsw (embedding vector_cosine_ops)"
                    )
                except Exception:
                    pass
        except Exception as e:
            raise VectorStoreError(f"Postgres schema creation failed: {e}") from e

    def upsert(self, records: list[EmbeddedIntentRecord]) -> None:
        if not records:
            return
        try:
            with self._conn.cursor() as cur:
                for r in records:
                    cur.execute(
                        f"""
                        INSERT INTO {self._table}
                            (id, intent_text, group_intent, action_name, status, metadata, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s)
                        ON CONFLICT (id) DO UPDATE SET
                            intent_text = EXCLUDED.intent_text,
                            group_intent = EXCLUDED.group_intent,
                            action_name = EXCLUDED.action_name,
                            status = EXCLUDED.status,
                            metadata = EXCLUDED.metadata,
                            embedding = EXCLUDED.embedding
                        """,
                        (
                            r.id,
                            r.intent_text,
                            r.group_intent,
                            r.action_name,
                            r.status,
                            json.dumps(r.metadata or {}, ensure_ascii=False),
                            r.embedding,
                        ),
                    )
        except Exception as e:
            raise VectorStoreError(f"Postgres upsert failed: {e}") from e

    def _build_where(self, filters: dict[str, Any] | None) -> tuple[str, list[Any]]:
        if not filters:
            return "", []
        clauses: list[str] = []
        params: list[Any] = []
        for k, v in filters.items():
            if k in _TOP_LEVEL:
                clauses.append(f"{k} = %s")
                params.append(v)
            else:
                clauses.append("metadata ->> %s = %s")
                params.extend([k, str(v)])
        return ("WHERE " + " AND ".join(clauses)) if clauses else "", params

    def search(
        self,
        embedding: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[IntentMatch]:
        where_sql, params = self._build_where(filters)
        sql = (
            f"SELECT id, intent_text, group_intent, action_name, status, metadata, "
            f"       1 - (embedding <=> %s) AS similarity "
            f"FROM {self._table} {where_sql} "
            f"ORDER BY embedding <=> %s ASC LIMIT %s"
        )
        try:
            with self._conn.cursor() as cur:
                cur.execute(sql, [embedding, *params, embedding, top_k])
                rows = cur.fetchall()
                cols = [d.name for d in cur.description]
        except Exception as e:
            raise VectorStoreError(f"Postgres search failed: {e}") from e

        matches: list[IntentMatch] = []
        for row in rows:
            r = dict(zip(cols, row))
            md = r["metadata"] if isinstance(r["metadata"], dict) else json.loads(r["metadata"] or "{}")
            sim = float(r["similarity"])
            score = max(0.0, min(1.0, (sim + 1.0) / 2.0))
            matches.append(
                IntentMatch(
                    id=r["id"],
                    intent_text=r["intent_text"],
                    group_intent=r["group_intent"],
                    action_name=r["action_name"],
                    score=round(score, 6),
                    status=r["status"],
                    metadata=md,
                )
            )
        return matches

    def delete(self, ids: list[str]) -> int:
        if not ids:
            return 0
        try:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {self._table} WHERE id = ANY(%s)", (list(ids),)
                )
                return cur.rowcount
        except Exception as e:
            raise VectorStoreError(f"Postgres delete failed: {e}") from e

    def list_ids(self) -> list[str]:
        try:
            with self._conn.cursor() as cur:
                cur.execute(f"SELECT id FROM {self._table}")
                return [r[0] for r in cur.fetchall()]
        except Exception as e:
            raise VectorStoreError(f"Postgres list_ids failed: {e}") from e

    def delete_collection(self) -> None:
        try:
            with self._conn.cursor() as cur:
                cur.execute(f"DROP TABLE IF EXISTS {self._table}")
            self._ensure_schema()
        except Exception as e:
            raise VectorStoreError(f"Postgres delete_collection failed: {e}") from e

    def health_check(self) -> bool:
        try:
            with self._conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
            return True
        except Exception:
            return False
