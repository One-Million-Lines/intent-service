"""Typer-based CLI."""
from __future__ import annotations

import json
import sys

import typer

from ..app.api.deps import get_container, reset_container_cache
from ..app.core.config import get_settings

app = typer.Typer(help="intent-service command line interface.", add_completion=False)


@app.command()
def health() -> None:
    """Check service health."""
    c = get_container()
    ok = c.store.health_check()
    payload = {
        "status": "ok" if ok else "degraded",
        "embedding_provider": c.embedder.name,
        "vector_store": c.store.name,
    }
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def ingest(
    file_path: str = typer.Argument(..., help="Path to CSV file."),
    strict: bool = typer.Option(False, "--strict", help="Fail on first invalid row."),
    replace_existing: bool = typer.Option(
        False, "--replace", help="Delete collection before ingesting."
    ),
) -> None:
    """Ingest a CSV file."""
    c = get_container()
    report = c.ingestion.ingest_csv(
        file_path=file_path, strict=strict, replace_existing=replace_existing
    )
    typer.echo(report.model_dump_json(indent=2))


@app.command()
def search(
    text: str = typer.Argument(..., help="Query text."),
    top_k: int = typer.Option(None, "--top-k", "-k", help="How many results."),
    filter_: list[str] = typer.Option(
        None, "--filter", "-f", help="Filter as key=value. Can be repeated."
    ),
) -> None:
    """Search for matching intents."""
    c = get_container()
    filters: dict[str, str] = {}
    for entry in filter_ or []:
        if "=" not in entry:
            typer.echo(f"Invalid --filter '{entry}', expected key=value", err=True)
            raise typer.Exit(code=2)
        k, v = entry.split("=", 1)
        filters[k.strip()] = v.strip()
    matches = c.search.search(text, top_k=top_k, filters=filters or None)
    payload = {
        "query": text,
        "top_k": top_k or get_settings().top_k_default,
        "matches": [m.model_dump() for m in matches],
    }
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def reset() -> None:
    """Delete the configured collection (if the store supports it)."""
    c = get_container()
    c.store.delete_collection()
    reset_container_cache()
    typer.echo(json.dumps({"status": "ok", "action": "reset"}))


@app.command()
def sync(
    directory: str = typer.Argument(..., help="Directory containing CSV files."),
    pattern: str = typer.Option("*.csv", "--pattern", help="Glob pattern."),
    strict: bool = typer.Option(False, "--strict", help="Fail on first invalid row."),
) -> None:
    """Sync the vector store to match every CSV in a directory.

    - Upserts every active row.
    - Deletes rows missing from the CSVs or explicitly marked status=inactive.
    """
    c = get_container()
    report = c.ingestion.sync_directory(directory, strict=strict, pattern=pattern)
    typer.echo(report.model_dump_json(indent=2))


@app.command()
def serve(
    host: str = typer.Option(None, "--host", help="Override API_HOST."),
    port: int = typer.Option(None, "--port", help="Override API_PORT."),
    reload: bool = typer.Option(False, "--reload", help="Enable autoreload."),
) -> None:
    """Start the FastAPI server. Reads API_HOST / API_PORT from environment."""
    import uvicorn

    s = get_settings()
    uvicorn.run(
        "intent_service.app.main:app",
        host=host or s.api_host,
        port=port or s.api_port,
        reload=reload,
    )


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())
