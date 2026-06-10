from intent_service.app.ingestion.validators import (
    deterministic_id,
    normalize_text,
    validate_row,
)


def test_normalize_text_trims_and_collapses():
    assert normalize_text("  hello   world  ") == "hello world"
    assert normalize_text("Mixed CASE") == "Mixed CASE"
    assert normalize_text("") == ""
    assert normalize_text(None) == ""  # type: ignore[arg-type]


def test_deterministic_id_is_stable_and_unique():
    a = deterministic_id("remind me", "reminders", "create_reminder")
    b = deterministic_id("remind me", "reminders", "create_reminder")
    c = deterministic_id("remind me", "reminders", "DIFFERENT")
    assert a == b
    assert a != c
    assert len(a) == 64


def test_deterministic_id_ignores_whitespace_diffs():
    a = deterministic_id("  remind me  ", "reminders", "create_reminder")
    b = deterministic_id("remind me", "reminders", "create_reminder")
    assert a == b


def test_validate_row_detects_missing_and_empty():
    assert validate_row({"intent_text": "x", "group_intent": "y", "action_name": "z"}) == []
    errs = validate_row({"intent_text": "", "group_intent": "y", "action_name": "z"})
    assert errs and "intent_text" in errs[0]
    errs = validate_row({"intent_text": "x"})
    assert any("group_intent" in e for e in errs)
    assert any("action_name" in e for e in errs)
