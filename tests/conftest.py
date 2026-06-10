"""Shared pytest fixtures."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

# Force test-friendly defaults BEFORE settings cache is built.
os.environ.setdefault("EMBEDDING_PROVIDER", "dummy")
os.environ.setdefault("VECTOR_STORE", "memory")
os.environ.setdefault("VECTOR_DIMENSION", "64")
os.environ.setdefault("LOG_LEVEL", "WARNING")

from intent_service.app.api.deps import get_container, reset_container_cache  # noqa: E402
from intent_service.app.core.config import reset_settings_cache  # noqa: E402


EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(autouse=True)
def _reset_caches():
    reset_container_cache()
    reset_settings_cache()
    yield
    reset_container_cache()
    reset_settings_cache()


@pytest.fixture
def container():
    return get_container()


@pytest.fixture
def example_csv() -> Path:
    return EXAMPLES_DIR / "intents.csv"


@pytest.fixture
def tmp_csv(tmp_path: Path) -> Path:
    p = tmp_path / "intents.csv"
    p.write_text(
        "intent_text,group_intent,action_name,language\n"
        '"remind me tomorrow","reminders","create_reminder","en"\n'
        '"schedule a meeting","calendar","create_event","en"\n'
        '"show unread emails","email","list_unread_emails","en"\n',
        encoding="utf-8",
    )
    return p
