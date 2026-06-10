intent-service
==============

Open source, generic intent matching service.

Define intents in flat CSV files, generate embeddings with a pluggable
multi-language provider, store them in a pluggable vector store (memory,
Chroma, Qdrant, SQLite+sqlite-vec, or Postgres+pgvector), and query the
top matching intents via a small REST API or a Typer CLI.


Features
--------

- FastAPI HTTP API: /health, /v1/intents/search, /v1/intents/ingest
- Typer CLI: ingest, sync, search, health, reset, serve
- Standalone sync script for cron/CI: scripts/sync_intents.py
- Pluggable EmbeddingProvider:
    * dummy (deterministic, for tests / demos)
    * openai (multilingual)
    * gemma (multilingual, local or Google API)
    * sentence_transformers (any HF model)
- Pluggable VectorStore:
    * memory   - in-process, default
    * chroma   - file-backed, local persistence
    * qdrant   - server, production-grade
    * sqlite   - file-backed, via the sqlite-vec extension
    * postgres - server, via pgvector extension (auto CREATE EXTENSION + table)
- Status column per intent (active/inactive) — searches return only "active"
  rows by default; sync deletes inactive/orphaned rows from the store.
- Multilingual out of the box (English, French, German examples included).
- Pluggable Ranker (default = vector-only cosine passthrough).
- Deterministic intent IDs (sha256 of intent_text + group_intent + action_name).
- Extra CSV columns are stored as metadata.
- Structured error responses.
- Structured logging; user text NOT logged by default.
- Pydantic v2 models, type hints, MIT license.
- API port configurable via API_PORT env var.


Architecture
------------

    CSV files (one or many)
       ->  CsvIntentLoader   (validation, dedup, ID generation, status)
       ->  IntentIngestionService
                ->  EmbeddingProvider   (interface)
                ->  VectorStore         (interface)
       ->  IntentSearchService
                ->  EmbeddingProvider
                ->  VectorStore
                ->  Ranker
       ->  FastAPI / Typer CLI / standalone sync script

The API layer depends only on interfaces. Providers are selected via
configuration. Adding a new provider does not touch the API.


Folder structure
----------------

    intent_service/
      app/
        api/        - FastAPI routes, schemas, DI container
        core/       - config, logging, errors
        domain/     - models + Protocol interfaces
        embeddings/ - dummy, openai, gemma, sentence_transformers + factory
        storage/    - memory, chroma, qdrant, sqlite, postgres + factory
        ingestion/  - CSV loader + validators
        ranking/    - cosine passthrough
        services/   - ingestion service (incl. sync), search service
        main.py     - FastAPI app
      cli/
        main.py     - Typer CLI (incl. serve, sync)
    scripts/
      sync_intents.py  - Standalone script to sync a CSV directory
    tests/
    examples/
      intents.csv      - Multilingual example with status column
    Dockerfile
    docker-compose.yml - api + qdrant + postgres (pgvector)
    pyproject.toml
    .env.example
    LICENSE
    README.txt


Quick start
-----------

1. Create a virtualenv and install:

       python -m venv .venv
       source .venv/bin/activate
       pip install -e ".[dev]"

   Add extras as needed:
       ".[dev,openai,gemma,chroma,qdrant,sqlite,postgres]"

2. Configure:

       cp .env.example .env

   Defaults use the dummy embedding provider + memory store, so the
   service works out of the box with no API keys.

3. Run the API:

       intent-service serve                    # uses API_PORT from .env
       intent-service serve --port 9000        # override
       # or directly:
       uvicorn intent_service.app.main:app --reload --port ${API_PORT:-8000}

4. Ingest the example CSV:

       intent-service ingest ./examples/intents.csv

5. Search:

       intent-service search "help me reply to this email" --top-k 3

   NOTE: The default store is `memory` (lost between processes). For CLI
   workflows where ingest and search run in separate processes, use a
   persistent store:

       VECTOR_STORE=sqlite intent-service ingest ./examples/intents.csv
       VECTOR_STORE=sqlite intent-service search "help me reply" --top-k 3


Environment variables
---------------------

See .env.example. Important ones:

    API_HOST              bind address (default 0.0.0.0)
    API_PORT              HTTP port (default 8000) — honored by `serve` + Docker

    EMBEDDING_PROVIDER    dummy | openai | sentence_transformers | gemma
    EMBEDDING_MODEL       e.g. text-embedding-3-small, all-MiniLM-L6-v2
    EMBEDDING_BATCH_SIZE  default 100
    OPENAI_API_KEY        required for the openai provider

    GEMMA_BACKEND         sentence_transformers (local HF) | google_genai
    GEMMA_MODEL           default google/embeddinggemma-300m
    GOOGLE_API_KEY        required for google_genai backend

    VECTOR_STORE          memory | chroma | qdrant | sqlite | postgres
    VECTOR_DIMENSION      used by dummy + qdrant collection creation
    COLLECTION_NAME       collection / table name

    CHROMA_PATH           local chroma persistence dir
    QDRANT_URL            e.g. http://localhost:6333
    SQLITE_PATH           SQLite file (default ./data/intents.sqlite)
    POSTGRES_DSN          e.g. postgresql://user:pass@host:5432/db
    POSTGRES_TABLE        default intent_embeddings

    TOP_K_DEFAULT / TOP_K_MAX
    LOG_LEVEL / LOG_USER_TEXT


CSV format
----------

Required columns:

    intent_text,group_intent,action_name

Optional columns:

    status              "active" (default) or "inactive". Inactive rows are
                        never inserted and are removed from the store on sync.
    <anything else>     Stored as metadata.

Example (multilingual, with status):

    intent_text,group_intent,action_name,status,language
    "remind me tomorrow","reminders","create_reminder","active","en"
    "rappelle-moi demain","reminders","create_reminder","active","fr"
    "old intent","legacy","old_action","inactive","en"

Validation:
- intent_text, group_intent, action_name must be non-empty.
- Duplicate rows (same id) inside a CSV are silently de-duplicated.
- Invalid rows are skipped and reported, unless --strict.


Multi-language embeddings
-------------------------

Two multilingual providers ship in v1, both selectable through
EMBEDDING_PROVIDER:

  1. openai
     Model: text-embedding-3-small (1536 dims) or text-embedding-3-large
     (3072 dims). Both natively multilingual.

         EMBEDDING_PROVIDER=openai
         EMBEDDING_MODEL=text-embedding-3-small
         OPENAI_API_KEY=sk-...

  2. gemma
     Google's open-weights EmbeddingGemma family (multilingual, 768 dims).
     Two backends:

       a) Local via sentence-transformers (default):
              EMBEDDING_PROVIDER=gemma
              GEMMA_BACKEND=sentence_transformers
              GEMMA_MODEL=google/embeddinggemma-300m
          Requires `pip install ".[gemma]"` and a HuggingFace login for
          gated models (`huggingface-cli login`).

       b) Hosted via Google GenAI:
              EMBEDDING_PROVIDER=gemma
              GEMMA_BACKEND=google_genai
              GEMMA_MODEL=gemini-embedding-001
              GOOGLE_API_KEY=...
          Requires `pip install ".[gemma]"` (google-genai package).

When switching providers, remember to clear/migrate your store — vectors
from one model are not comparable to another.


Sync script (the recommended way to manage intents)
---------------------------------------------------

Use the sync workflow when you maintain intents in one or more CSV files
on disk and want the vector store to mirror them exactly.

  scripts/sync_intents.py <directory> [--pattern '*.csv'] [--strict] [--quiet]

What it does:

  1. Reads every CSV file in <directory> (default pattern: *.csv).
  2. Validates rows; rows with status="inactive" are flagged for removal.
  3. Calls the configured embedding provider in batches.
  4. Upserts every active row into the configured vector store (existing
     rows are updated thanks to the deterministic id).
  5. Deletes from the store any id that is either:
        - not present in any CSV (orphaned), OR
        - present with status=inactive.

Example: maintain intents in ./my-intents/ and store them in SQLite.

    # .env or shell environment:
    VECTOR_STORE=sqlite
    SQLITE_PATH=./data/intents.sqlite
    EMBEDDING_PROVIDER=openai
    EMBEDDING_MODEL=text-embedding-3-small
    OPENAI_API_KEY=sk-...

    python scripts/sync_intents.py ./my-intents/

Output is a JSON report:

    {
      "status": "success",
      "files_processed": 3,
      "rows_read": 142,
      "rows_valid": 140,
      "rows_invalid": 2,
      "upserted": 138,
      "deleted": 5,
      "deleted_ids": ["...", "..."],
      "errors": [{"row": 7, "error": "intents-a.csv:7 Empty value for action_name"}]
    }

Exit code is 0 when there are no invalid rows, 1 otherwise — convenient
for CI.

Equivalent CLI command:

    intent-service sync ./my-intents/ --pattern '*.csv'

Equivalent cron entry (every 10 minutes):

    */10 * * * *  cd /opt/intent-service && \
        .venv/bin/python scripts/sync_intents.py ./my-intents/ --quiet \
        >> /var/log/intent-sync.log 2>&1

The script does not depend on the API process and is safe to run while
the API is serving requests; vector store writes are atomic per record.


API
---

GET /health

    {"status": "ok", "embedding_provider": "openai", "vector_store": "sqlite"}

POST /v1/intents/search

    Request:
      { "text": "remind me to call John tomorrow", "top_k": 5, "filters": {} }

    By default only active intents are returned. To include inactive ones:
      { "text": "...", "filters": {"status": "any"} }
    Or to query only inactive ones:
      { "text": "...", "filters": {"status": "inactive"} }

    Response:
    {
      "query": "...",
      "top_k": 5,
      "matches": [
        {
          "id": "...",
          "intent_text": "...",
          "group_intent": "...",
          "action_name": "...",
          "score": 0.91,
          "status": "active",
          "metadata": {"language": "en"}
        }
      ]
    }

POST /v1/intents/ingest

    Request: { "file_path": "./examples/intents.csv", "strict": false,
               "replace_existing": false }
    Response: IngestionReport


CLI
---

    intent-service health
    intent-service ingest ./examples/intents.csv [--strict] [--replace]
    intent-service sync   ./examples            [--pattern '*.csv'] [--strict]
    intent-service search "user text" --top-k 5 --filter group_intent=email
    intent-service reset
    intent-service serve  [--host 0.0.0.0] [--port 8000] [--reload]


Docker
------

Single container:

    docker build -t intent-service .
    docker run --rm -p 8000:8000 --env-file .env intent-service

The CMD is `intent-service serve`, which honors API_PORT from the env.
Change the port with:

    docker run --rm -p 9000:9000 -e API_PORT=9000 --env-file .env intent-service

Full stack (Qdrant + Postgres):

    docker compose up --build

Then ingest from inside the api container:

    docker compose exec api intent-service ingest ./examples/intents.csv
    docker compose exec api intent-service sync ./examples


Setting up Postgres + pgvector
------------------------------

Either use the bundled Compose service (image pgvector/pgvector:pg16) or
point POSTGRES_DSN at any Postgres with the `vector` extension available.
The store will execute on startup:

    CREATE EXTENSION IF NOT EXISTS vector;
    CREATE TABLE IF NOT EXISTS intent_embeddings (
        id TEXT PRIMARY KEY,
        intent_text TEXT NOT NULL,
        group_intent TEXT NOT NULL,
        action_name TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'active',
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        embedding vector(<EMBEDDING_DIM>)
    );
    CREATE INDEX IF NOT EXISTS idx_intent_embeddings_status ON intent_embeddings(status);
    CREATE INDEX IF NOT EXISTS idx_intent_embeddings_emb
        ON intent_embeddings USING hnsw (embedding vector_cosine_ops);


Setting up SQLite + sqlite-vec
------------------------------

No external server. The store auto-creates the schema and loads the
sqlite-vec extension on connect. Just set:

    VECTOR_STORE=sqlite
    SQLITE_PATH=./data/intents.sqlite

Install the extension via the extra:

    pip install ".[sqlite]"


Adding a new embedding provider
-------------------------------

1. Implement BaseEmbeddingProvider (embed_text, embed_texts, dimension).
2. Register in intent_service/app/embeddings/factory.py.
3. Extend EmbeddingProviderName in core/config.py.


Adding a new vector store
-------------------------

1. Implement BaseVectorStore (upsert, search, delete, list_ids,
   delete_collection, health_check).
2. Register in intent_service/app/storage/factory.py.
3. Extend VectorStoreName in core/config.py.


Tests
-----

    pip install -e ".[dev]"
    pytest

The dev extra includes sqlite-vec, so the SQLite store tests run by
default. Tests use the dummy embedding provider, so no API keys are
required. Qdrant and Postgres tests need live servers and are not
included in the default suite.


Roadmap
-------

- Hybrid (keyword + vector) ranker
- Optional LLM reranker
- Async ingestion via /v1/intents/ingest with background tasks
- Auth + rate limiting
- Metrics endpoint
- Postgres + Qdrant integration tests


Contributing
------------

PRs welcome. Keep the code boring and modular. Run ruff and pytest before
opening a PR. New providers/stores should not change the API or service
layers.


License
-------

MIT. See LICENSE.
