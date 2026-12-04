"""Shared fixtures: isolated settings, temporary stores and realistic schedule data."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SWL_PII_SECRET", "unit-test-secret-0123456789abcdef")
os.environ.setdefault("SWL_CARBON_PROVIDER", "cpu_model")
os.environ.setdefault("SWL_VECTOR_BACKEND", "local")
os.environ.setdefault("SWL_LLM_MODE", "rules")

from src.config import Settings, reset_settings_cache  # noqa: E402
from src.domain import BehavioralEvent, ScheduleEvent  # noqa: E402

REFERENCE = datetime(2026, 11, 27, 8, 0)


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    # Keep every test hermetic: a locally configured .env must never leak into tests.
    env_file = tmp_path / "test.env"
    env_file.write_text("SWL_LLM_MODE=rules\n", encoding="utf-8")
    monkeypatch.setenv("SWL_ENV_FILE", str(env_file))
    monkeypatch.setenv("SWL_FEATURE_DB", f"sqlite:///{tmp_path / 'features.db'}")
    monkeypatch.setenv("SWL_LINEAGE_PATH", str(tmp_path / "lineage.jsonl"))
    monkeypatch.setenv("SWL_CARBON_PROVIDER", "cpu_model")
    monkeypatch.setenv("SWL_VECTOR_BACKEND", "local")
    monkeypatch.setenv("SWL_RATE_LIMIT_CAPACITY", "100")
    monkeypatch.setenv("SWL_RATE_LIMIT_REFILL_PER_S", "10")
    monkeypatch.setenv("SWL_LLM_MODE", "rules")
    monkeypatch.setenv("SWL_ASSISTANT_DATA_PATH", str(tmp_path / "assistant.json"))
    monkeypatch.setenv("SWL_GOOGLE_SHEET_ID", "")
    monkeypatch.setenv("SWL_GOOGLE_CALENDAR_ID", "primary")
    monkeypatch.setenv(
        "SWL_GOOGLE_CLIENT_SECRET_PATH", str(tmp_path / "credentials" / "client_secret.json")
    )
    monkeypatch.setenv("SWL_GOOGLE_TOKEN_PATH", str(tmp_path / "credentials" / "token.json"))
    monkeypatch.setenv("SWL_UI_GOOGLE_SYNC", "false")
    monkeypatch.setenv("SWL_GOOGLE_CALENDAR_WRITE_CONSENT", "false")
    monkeypatch.setenv("SWL_GOOGLE_SHEETS_WRITE_CONSENT", "false")
    reset_settings_cache()
    return Settings()  # type: ignore[call-arg]


def make_event(
    event_id: str,
    title: str,
    start: datetime,
    minutes: int = 60,
    category: str = "meeting",
    priority: int = 3,
    attendees: list[str] | None = None,
) -> ScheduleEvent:
    return ScheduleEvent(
        id=event_id,
        title=title,
        start=start,
        end=start + timedelta(minutes=minutes),
        category=category,  # type: ignore[arg-type]
        priority=priority,
        attendees=attendees or [],
    )


def make_behaviors() -> list[BehavioralEvent]:
    return [
        BehavioralEvent(ts=REFERENCE, kind="sleep_hours", value=6.2),
        BehavioralEvent(ts=REFERENCE, kind="mood", value=2.8),
        BehavioralEvent(ts=REFERENCE, kind="interruptions", value=9),
    ]


@pytest.fixture
def client(settings: Settings):
    from fastapi.testclient import TestClient

    from api.main import create_app

    with TestClient(create_app(settings)) as test_client:
        yield test_client
