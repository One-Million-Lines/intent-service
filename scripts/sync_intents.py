#!/usr/bin/env python3
"""Standalone CSV → vector store sync script.

Usage:
    python scripts/sync_intents.py <directory> [--pattern '*.csv'] [--strict]

Reads every CSV file in <directory> (default pattern: *.csv) and brings the
configured vector store into sync:

  * Upserts every row whose `status` is "active" (default when the column is
    missing or empty).
  * Deletes any row in the store that is missing from the CSVs OR whose
    `status` column is "inactive".

Configuration is taken from environment variables / the `.env` file in the
project root (see `.env.example`). The script does NOT depend on the API
process and is safe to run from cron.
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="Directory containing CSV files.")
    parser.add_argument("--pattern", default="*.csv", help="Glob pattern (default: *.csv).")
    parser.add_argument("--strict", action="store_true", help="Fail on first invalid row.")
    parser.add_argument(
        "--quiet", action="store_true", help="Print only the summary, not the deleted_ids list."
    )
    args = parser.parse_args(argv)

    # Imported inside main so --help works without building the container.
    from intent_service.app.api.deps import get_container

    container = get_container()
    report = container.ingestion.sync_directory(
        args.directory, strict=args.strict, pattern=args.pattern
    )

    out = report.model_dump()
    if args.quiet:
        out.pop("deleted_ids", None)
        out.pop("errors", None)
    print(json.dumps(out, indent=2))
    return 0 if report.rows_invalid == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
