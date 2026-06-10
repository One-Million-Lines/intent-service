import pytest

from intent_service.app.core.errors import CsvValidationError
from intent_service.app.ingestion.csv_loader import CsvIntentLoader


def test_load_valid_csv(tmp_csv):
    loader = CsvIntentLoader()
    records, errors = loader.load(tmp_csv)
    assert errors == []
    assert len(records) == 3
    assert records[0].intent_text == "remind me tomorrow"
    assert records[0].metadata == {"language": "en"}


def test_load_missing_required_column(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("intent_text,group_intent\n'x','y'\n", encoding="utf-8")
    with pytest.raises(CsvValidationError):
        CsvIntentLoader().load(p)


def test_load_skips_invalid_rows(tmp_path):
    p = tmp_path / "mixed.csv"
    p.write_text(
        "intent_text,group_intent,action_name\n"
        '"good","g","a"\n'
        '"","g","a"\n'
        '"good2","g","a"\n',
        encoding="utf-8",
    )
    records, errors = CsvIntentLoader().load(p, strict=False)
    assert len(records) == 2
    assert len(errors) == 1
    assert errors[0][0] == 3  # row number


def test_load_strict_raises(tmp_path):
    p = tmp_path / "mixed.csv"
    p.write_text(
        "intent_text,group_intent,action_name\n"
        '"","g","a"\n',
        encoding="utf-8",
    )
    with pytest.raises(CsvValidationError):
        CsvIntentLoader().load(p, strict=True)


def test_load_deduplicates(tmp_path):
    p = tmp_path / "dup.csv"
    p.write_text(
        "intent_text,group_intent,action_name\n"
        '"same","g","a"\n'
        '"same","g","a"\n',
        encoding="utf-8",
    )
    records, errors = CsvIntentLoader().load(p)
    assert len(records) == 1
    assert errors == []


def test_load_extra_columns_in_metadata(tmp_path):
    p = tmp_path / "extra.csv"
    p.write_text(
        "intent_text,group_intent,action_name,language,priority\n"
        '"hi","g","a","en","high"\n',
        encoding="utf-8",
    )
    records, _ = CsvIntentLoader().load(p)
    assert records[0].metadata == {"language": "en", "priority": "high"}


def test_file_not_found():
    with pytest.raises(CsvValidationError):
        CsvIntentLoader().load("/nonexistent/path.csv")
