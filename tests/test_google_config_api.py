"""GUI-driven Google configuration endpoints (no live Google calls)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

CLIENT_SECRET = json.dumps(
    {
        "installed": {
            "client_id": "unit-test.apps.googleusercontent.com",
            "client_secret": "unit-test-secret",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": ["http://localhost"],
        }
    }
)


def _isolate(client: TestClient, tmp_path: Path, monkeypatch) -> None:
    env = tmp_path / "test.env"
    env.write_text("SWL_LLM_MODE=rules\n", encoding="utf-8")
    monkeypatch.setenv("SWL_ENV_FILE", str(env))
    settings = client.app.state.ctx.settings
    settings.google_client_secret_path = str(tmp_path / "client_secret.json")
    settings.google_token_path = str(tmp_path / "token.json")


def test_google_config_status_defaults_to_local_only(client: TestClient) -> None:
    payload = client.get("/v1/google/config").json()
    assert payload["sheet_id"] == ""
    assert payload["client_secret_present"] is False
    assert payload["token_present"] is False
    assert payload["ui_google_sync"] is False
    assert payload["setup_complete"] is False


def test_google_config_save_updates_runtime_and_env(
    client: TestClient, tmp_path: Path, monkeypatch
) -> None:
    _isolate(client, tmp_path, monkeypatch)
    response = client.post(
        "/v1/google/config",
        json={
            "sheet_id": "https://docs.google.com/spreadsheets/d/abc123/edit#gid=0",
            "calendar_id": "work",
            "client_secret_json": CLIENT_SECRET,
            "enable_sync": True,
            "calendar_write_consent": True,
            "sheets_write_consent": True,
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["sheet_id"] == "abc123"
    assert payload["sheet_url"] == "https://docs.google.com/spreadsheets/d/abc123/edit"
    assert payload["calendar_id"] == "work"
    assert payload["client_secret_present"] is True
    assert payload["token_present"] is False
    assert payload["ui_google_sync"] is True
    assert payload["setup_complete"] is False
    assert "unit-test-secret" not in response.text

    env = (tmp_path / "test.env").read_text(encoding="utf-8")
    assert "SWL_GOOGLE_SHEET_ID=abc123" in env
    assert "SWL_GOOGLE_CALENDAR_ID=work" in env
    assert "SWL_UI_GOOGLE_SYNC=true" in env
    assert "SWL_GOOGLE_CALENDAR_WRITE_CONSENT=true" in env

    health = client.get("/health").json()
    assert health["google_sheets_configured"] is True
    assert health["google_calendar_configured"] is True
    assert health["google_sheet_url"] == payload["sheet_url"]
    assert health["ui_google_sync"] is True


def test_google_config_rejects_invalid_client_secret(
    client: TestClient, tmp_path: Path, monkeypatch
) -> None:
    _isolate(client, tmp_path, monkeypatch)
    response = client.post("/v1/google/config", json={"client_secret_json": "{}"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_google_connect_requires_client_secret(client: TestClient, tmp_path: Path, monkeypatch) -> None:
    _isolate(client, tmp_path, monkeypatch)
    response = client.post("/v1/google/connect", json={})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "GOOGLE_NOT_CONFIGURED"


def test_google_connect_runs_oauth_and_reports_ready(
    client: TestClient, tmp_path: Path, monkeypatch
) -> None:
    _isolate(client, tmp_path, monkeypatch)
    settings = client.app.state.ctx.settings
    Path(settings.google_client_secret_path).write_text(CLIENT_SECRET, encoding="utf-8")
    token_path = Path(settings.google_token_path)

    def fake_connect() -> str:
        token_path.write_text('{"token":"unit-test"}', encoding="utf-8")
        return "connected"

    monkeypatch.setattr(client.app.state.ctx.google_workflow_ctx, "connect_credentials", fake_connect)
    response = client.post("/v1/google/connect", json={})
    assert response.status_code == 200, response.text
    assert response.json()["started"] is True

    for _ in range(50):
        payload = client.get("/v1/google/config").json()
        if payload["token_present"] and not payload["oauth_in_progress"]:
            break
        time.sleep(0.02)
    assert payload["token_present"] is True
    assert payload["oauth_in_progress"] is False
