"""CSV loader. Default delimiter is comma; configurable. UTF-8."""
from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

from ..core.errors import CsvValidationError
from ..domain.models import IntentRecord
from .validators import (
    REQUIRED_COLUMNS,
    RESERVED_COLUMNS,
    deterministic_id,
    normalize_status,
    normalize_text,
    validate_row,
)


class CsvIntentLoader:
    def __init__(self, delimiter: str = ",", encoding: str = "utf-8") -> None:
        self.delimiter = delimiter
        self.encoding = encoding

    def iter_rows(self, file_path: str | Path) -> Iterator[tuple[int, dict[str, str]]]:
        path = Path(file_path)
        if not path.exists():
            raise CsvValidationError(f"CSV file not found: {file_path}")
        with path.open("r", encoding=self.encoding, newline="") as f:
            reader = csv.DictReader(f, delimiter=self.delimiter)
            if not reader.fieldnames:
                raise CsvValidationError("CSV has no header row.")
            missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
            if missing:
                raise CsvValidationError(
                    f"CSV missing required columns: {', '.join(missing)}"
                )
            for i, row in enumerate(reader, start=2):  # 1 = header
                yield i, row

    def load(self, file_path: str | Path, strict: bool = False) -> tuple[
        list[IntentRecord], list[tuple[int, str]]
    ]:
        """Return (valid_records, errors). Errors are (row_number, message)."""
        records: list[IntentRecord] = []
        errors: list[tuple[int, str]] = []
        seen_ids: set[str] = set()
        for row_num, row in self.iter_rows(file_path):
            row_errors = validate_row(row)
            if row_errors:
                msg = "; ".join(row_errors)
                if strict:
                    raise CsvValidationError(f"Row {row_num}: {msg}")
                errors.append((row_num, msg))
                continue
            intent_text = normalize_text(row["intent_text"])
            group_intent = normalize_text(row["group_intent"])
            action_name = normalize_text(row["action_name"])
            try:
                status = normalize_status(row.get("status"))
            except ValueError as e:
                if strict:
                    raise CsvValidationError(f"Row {row_num}: {e}") from e
                errors.append((row_num, str(e)))
                continue
            metadata = {
                k: v
                for k, v in row.items()
                if k not in RESERVED_COLUMNS and v is not None and v != ""
            }
            rid = deterministic_id(intent_text, group_intent, action_name)
            if rid in seen_ids:
                # duplicate inside the same CSV — skip silently
                continue
            seen_ids.add(rid)
            records.append(
                IntentRecord(
                    id=rid,
                    intent_text=intent_text,
                    group_intent=group_intent,
                    action_name=action_name,
                    status=status,
                    metadata=metadata,
                )
            )
        return records, errors
