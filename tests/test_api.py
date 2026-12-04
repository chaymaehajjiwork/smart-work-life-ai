"""End-to-end API tests: contracts, privacy, lineage, carbon and rate limiting."""

from __future__ import annotations

from datetime import timedelta

from fastapi.testclient import TestClient

from src.config import Settings
from tests.conftest import REFERENCE, make_behaviors, make_event


def test_health_reports_real_backends(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["vector_backend"] == "LocalVectorStore"
    assert payload["carbon_backend"] == "cpu_model"
    assert response.headers["x-request-id"]


def test_health_exposes_google_sheet_link(client: TestClient) -> None:
    payload = client.get("/health").json()
    assert payload["google_sheets_configured"] is False
    assert payload["google_sheet_url"] is None

    client.app.state.ctx.settings.google_sheet_id = "abc123/with-slash"
    payload = client.get("/health").json()
    assert payload["google_sheet_url"] == (
        "https://docs.google.com/spreadsheets/d/abc123%2Fwith-slash/edit"
    )


def test_dashboard_ui_is_served_without_rate_limit(client: TestClient) -> None:
    page = client.get("/ui")
    assert page.status_code == 200
    assert "Smart Work-Life AI" in page.text
    assert "/ui/assets/styles.css" in page.text
    assert "/ui/assets/app.js" in page.text
    for element_id in (
        "googleStatus", "sheetLink", "introText", "assistantGoogle",
        "sheetSync", "sheetColumnLink", "agendaSync", "googleConfigPanel",
        "googleSheetInput", "googleCalendarInput", "clientSecretInput",
        "googleSaveBtn", "googleConnectBtn", "googleConfigStatus",
    ):
        assert f'id="{element_id}"' in page.text
    assert "Organisez votre journée" in page.text
    assert "Tâches" in page.text
    assert "Agenda" in page.text
    assert "Alarmes" in page.text
    assert "Console agent" not in page.text
    assert "Planifier une journée" not in page.text
    js = client.get("/ui/assets/app.js").text
    assert "/v1/assistant/organize" in js
    assert "googleHealth" in js
    assert "setSheetLinks" in js
    assert "https://sheets.google.com/" in js
    assert "assistantGoogle" in js
    assert "/v1/google/config" in js
    assert "/v1/google/connect" in js
    assert "/v1/agent/invoke" not in js

    for asset in ("/ui/assets/styles.css", "/ui/assets/app.js"):
        response = client.get(asset)
        assert response.status_code == 200, response.text
        assert response.text.strip()

    redirect = client.get("/", follow_redirects=False)
    assert redirect.status_code == 307
    assert redirect.headers["location"] == "/ui"


def test_agent_runs_multiple_tools_from_one_message(client: TestClient) -> None:
    response = client.post(
        "/v1/agent/invoke",
        json={"message": "/health /carbon", "language": "fr"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["plan"] == ["system.health", "greenops.carbon"]
    assert [call["tool"] for call in payload["tool_calls"]] == payload["plan"]
    assert all(call["success"] for call in payload["tool_calls"])
    assert "backend vecteur" in payload["answer"]
    assert payload["carbon"]["records"] >= 1
    carbon_call = next(call for call in payload["tool_calls"] if call["tool"] == "greenops.carbon")
    assert carbon_call["result"]["backend"] == "cpu_model"

    lineage = client.get(f"/v1/lineage/{payload['lineage_event_id']}")
    assert lineage.status_code == 200
    assert "system.health,greenops.carbon" in str(lineage.json()["event"]["run"]["facets"])


def test_agent_scrubs_pii_before_returning_tool_results(client: TestClient) -> None:
    response = client.post(
        "/v1/agent/invoke",
        json={
            "message": "/scrub",
            "context": {"text": "Contactez Jean Dupont à jean.dupont@example.com"},
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["plan"] == ["privacy.scrub"]
    call = payload["tool_calls"][0]
    scrub = call["result"]
    assert call["success"] is True
    assert scrub["safe"] is True
    assert "jean.dupont@example.com" not in str(payload)
    assert "Jean Dupont" not in str(payload)
    assert "EMAIL" in scrub["kinds"]
    assert "[PII_EMAIL_" in scrub["scrubbed_text"]


def test_agent_optimizes_from_natural_language_context(client: TestClient) -> None:
    events = [
        make_event("m1", "Strategy sync with Jean Dupont", REFERENCE + timedelta(hours=1), 120),
        make_event("m2", "Follow-up", REFERENCE + timedelta(hours=1, minutes=125), 90),
        make_event("f1", "Deep work", REFERENCE + timedelta(hours=5), 120, "focus"),
    ]
    response = client.post(
        "/v1/agent/invoke",
        json={
            "message": "Optimise ma journée puis montre-moi le carbone",
            "language": "fr",
            "context": {
                "entity_id": "employee-42",
                "events": [event.model_dump(mode="json") for event in events],
                "behaviors": [item.model_dump(mode="json") for item in make_behaviors()],
                "reference_time": (REFERENCE + timedelta(hours=9)).isoformat(),
            },
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "schedule.optimize" in payload["plan"]
    assert "greenops.carbon" in payload["plan"]
    optimize = next(call for call in payload["tool_calls"] if call["tool"] == "schedule.optimize")
    assert optimize["success"], optimize
    assert optimize["result"]["after"] < optimize["result"]["before"]
    assert optimize["result"]["guardrails_passed"] is True
    assert "Jean Dupont" not in str(payload)
    assert "Charge" in payload["answer"]


def test_optimize_end_to_end_with_xai_and_greenops(client: TestClient) -> None:
    events = [
        make_event("m1", "Strategy sync with Jean Dupont", REFERENCE + timedelta(hours=1), 120),
        make_event("m2", "Follow-up", REFERENCE + timedelta(hours=1, minutes=125), 90),
        make_event("f1", "Deep work", REFERENCE + timedelta(hours=5), 120, "focus"),
    ]
    response = client.post(
        "/v1/optimize",
        json={
            "entity_id": "employee-42",
            "events": [event.model_dump(mode="json") for event in events],
            "behaviors": [item.model_dump(mode="json") for item in make_behaviors()],
            "reference_time": (REFERENCE + timedelta(hours=9)).isoformat(),
            "language": "en",
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    recommendation = payload["recommendation"]
    assert "Jean Dupont" not in str(payload)
    assert "jean.dupont" not in str(payload).lower()
    assert recommendation["actions"]
    assert recommendation["factors"]
    assert recommendation["explanation"]
    assert recommendation["counterfactual"]
    assert recommendation["guardrails_passed"] is True
    assert payload["quality"]["passed"] is True
    assert payload["carbon"]["records"] >= 8
    assert payload["carbon"]["energy_kwh"] >= 0

    lineage = client.get(f"/v1/lineage/{payload['run_id']}")
    assert lineage.status_code == 200
    assert lineage.json()["event"]["run"]["runId"] == payload["run_id"]


def test_ingest_indexes_scrubbed_chunks_and_enables_retrieval(client: TestClient) -> None:
    events = [make_event("policy-doc", "Recovery policy: every ninety minute meeting needs a break", REFERENCE + timedelta(hours=1), 30)]
    ingest = client.post(
        "/v1/ingest",
        json={
            "entity_id": "employee-7",
            "events": [event.model_dump(mode="json") for event in events],
            "behaviors": [item.model_dump(mode="json") for item in make_behaviors()],
            "source": "handbook",
        },
    )
    assert ingest.status_code == 200, ingest.text
    assert ingest.json()["chunks_indexed"] >= 1
    assert ingest.json()["quality"]["passed"] is True

    optimize = client.post(
        "/v1/optimize",
        json={
            "entity_id": "employee-7",
            "events": [make_event("m1", "Team sync", REFERENCE + timedelta(hours=2), 90).model_dump(mode="json")],
            "reference_time": (REFERENCE + timedelta(hours=9)).isoformat(),
        },
    )
    assert optimize.status_code == 200, optimize.text
    assert optimize.json()["retrieval_hits"] >= 1


def test_validation_rejects_unknown_fields_and_bad_windows(client: TestClient) -> None:
    bad = make_event("bad", "Meeting", REFERENCE + timedelta(hours=2), 60)
    payload = bad.model_dump(mode="json")
    payload["end"] = (REFERENCE + timedelta(hours=1)).isoformat()
    response = client.post(
        "/v1/optimize",
        json={"entity_id": "u", "events": [payload], "malicious_field": "injected"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_quality_gate_returns_422(client: TestClient) -> None:
    event = make_event("q1", "Valid title", REFERENCE + timedelta(hours=1), 60)
    payload = event.model_dump(mode="json")
    payload["title"] = ""  # not-null / non-empty expectation
    response = client.post("/v1/ingest", json={"entity_id": "u", "events": [payload]})
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] in {"VALIDATION_ERROR", "DATA_QUALITY_FAILED"}


def test_rate_limit_returns_429(monkeypatch, tmp_path) -> None:
    from fastapi.testclient import TestClient

    from api.main import create_app

    monkeypatch.setenv("SWL_FEATURE_DB", f"sqlite:///{tmp_path / 'features.db'}")
    monkeypatch.setenv("SWL_LINEAGE_PATH", str(tmp_path / "lineage.jsonl"))
    monkeypatch.setenv("SWL_RATE_LIMIT_CAPACITY", "1")
    monkeypatch.setenv("SWL_RATE_LIMIT_REFILL_PER_S", "0.0001")
    monkeypatch.setenv("SWL_CARBON_PROVIDER", "cpu_model")
    from src.config import reset_settings_cache

    reset_settings_cache()
    settings = Settings()  # type: ignore[call-arg]
    with TestClient(create_app(settings)) as limited:
        assert limited.get("/health").status_code == 200  # exempt from limiting
        first = limited.post("/v1/optimize", json={"entity_id": "u", "events": []})
        assert first.status_code == 200
        second = limited.post("/v1/optimize", json={"entity_id": "u", "events": []})
        assert second.status_code == 429
        assert second.headers["retry-after"]
        assert second.json()["error"]["code"] == "RATE_LIMITED"


def test_carbon_metrics_endpoint(client: TestClient) -> None:
    client.get("/health")
    response = client.get("/v1/metrics/carbon")
    assert response.status_code == 200
    payload = response.json()
    assert payload["backend"] == "cpu_model"
    assert "energy_kwh" in payload["totals"]
