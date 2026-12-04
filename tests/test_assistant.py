"""Tests for the single-input LLM assistant: sheet, agenda and alarms."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from fastapi.testclient import TestClient

from src.assistant.planner import AssistantPlanner, extract_duration, parse_when
from src.governance.audit_logger import AuditLogger
from src.tools.sheets_tools import ASSISTANT_TASK_HEADERS
from tests.conftest import REFERENCE
from tests.test_calendar_tools import FakeCalendarService, FakeSheetsService

MESSAGE = (
    "Je dois finir le rapport à 14h pendant 90 min, "
    "appeler Paul à 16h et me rappeler 15 min avant"
)


def _organize(client: TestClient, message: str = MESSAGE):
    return client.post(
        "/v1/assistant/organize",
        json={
            "message": message,
            "reference_time": REFERENCE.isoformat(),
            "language": "fr",
        },
    )


def test_rules_planner_fills_sheet_agenda_and_alarms(client: TestClient) -> None:
    response = _organize(client)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["mode"] == "rules"
    assert payload["tasks_created"] == 2
    assert payload["calendar_created"] == 2
    assert payload["reminders_created"] == 1
    assert "2 tâche" in payload["answer"]

    tasks = payload["state"]["tasks"]
    assert "finir le rapport" in tasks[0]["title"]
    assert "appeler Paul" in tasks[1]["title"]
    assert not tasks[0]["title"].endswith("à")
    assert not tasks[1]["title"].endswith("à")
    assert tasks[0]["duration_minutes"] == 90

    agenda = payload["state"]["calendar"]
    assert agenda[0]["start"].startswith("2026-11-27T14:00")
    assert agenda[0]["end"].startswith("2026-11-27T15:30")
    assert agenda[1]["start"].startswith("2026-11-27T16:00")
    assert agenda[0]["task_id"] == tasks[0]["id"]

    alarm = payload["state"]["reminders"][0]
    assert alarm["trigger_at"].startswith("2026-11-27T15:45")
    assert "appeler Paul" in alarm["label"]
    assert alarm["channel"] == "browser"
    assert alarm["fired"] is False

    lineage = client.get(f"/v1/lineage/{payload['lineage_event_id']}")
    assert lineage.status_code == 200
    assert "assistant.organize" in str(lineage.json()["event"]["run"]["facets"])


def test_assistant_scrubs_pii_before_llm_and_store(client: TestClient) -> None:
    message = "Préparer le dossier de jean.dupont@example.com à 15h avec une alarme 5 min avant"
    response = _organize(client, message)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["pii_masked"] >= 1
    assert "jean.dupont@example.com" not in str(payload)
    assert "[PII_EMAIL_" in payload["state"]["tasks"][0]["title"]
    assert "avec une" not in payload["state"]["tasks"][0]["title"]
    assert payload["state"]["calendar"][0]["start"].startswith("2026-11-27T15:00")


def test_assistant_state_and_interactive_actions(client: TestClient) -> None:
    assert _organize(client).status_code == 200
    state = client.get("/v1/assistant/state").json()
    assert state["llm_mode"] == "rules"
    assert len(state["state"]["tasks"]) == 2

    task_id = state["state"]["tasks"][0]["id"]
    done = client.post(
        f"/v1/assistant/tasks/{task_id}/status", json={"status": "done"}
    )
    assert done.status_code == 200, done.text
    assert done.json()["state"]["tasks"][0]["status"] == "done"

    reminder_id = state["state"]["reminders"][0]["id"]
    ack = client.post(f"/v1/assistant/reminders/{reminder_id}/ack")
    assert ack.status_code == 200, ack.text
    assert ack.json()["state"]["reminders"][0]["fired"] is True

    missing = client.post("/v1/assistant/tasks/unknown/status", json={"status": "done"})
    assert missing.status_code == 422


def test_assistant_rejects_empty_input(client: TestClient) -> None:
    response = client.post("/v1/assistant/organize", json={"message": ""})
    assert response.status_code == 422


def test_time_and_duration_hints_are_deterministic() -> None:
    when, rest = parse_when("demain 9h", REFERENCE)
    assert when == datetime(2026, 11, 28, 9, 0)
    assert rest == ""

    when, _ = parse_when("lundi 14h30", REFERENCE)
    assert when is not None
    assert when.weekday() == 0 and when.hour == 14 and when.minute == 30

    assert extract_duration("pendant 1h30")[0] == 90
    assert extract_duration("pour 45 min")[0] == 45


PII_MESSAGE = "Préparer le dossier de jean.dupont@example.com à 15h avec une alarme 5 min avant"


def _enable_ui_google(
    client: TestClient, tmp_path: Any, *, sheet_id: str = "sheet-test"
) -> tuple[Any, FakeCalendarService, FakeSheetsService, Any]:
    """Turn on the UI write-through with in-memory Google services and a temp audit log."""
    ctx = client.app.state.ctx
    ctx.settings.ui_google_sync = True
    ctx.settings.google_calendar_write_consent = True
    ctx.settings.google_sheets_write_consent = True
    ctx.settings.google_sheet_id = sheet_id

    audit = AuditLogger(path=tmp_path / "ui-google-audit.jsonl", settings=ctx.settings)
    ctx.google_workflow_ctx.calendar.audit = audit
    ctx.google_workflow_ctx.sheets.audit = audit

    calendar = FakeCalendarService()
    calendar.events_resource.insert_result = {"id": "evt-ui-1"}
    sheets = FakeSheetsService()
    ctx.google_workflow_ctx.calendar._service = calendar
    ctx.google_workflow_ctx.sheets._service = sheets
    return ctx, calendar, sheets, audit.path


def test_ui_google_sync_is_off_by_default(client: TestClient) -> None:
    response = _organize(client)
    assert response.status_code == 200, response.text
    google = response.json()["google"]
    assert google["enabled"] is False
    assert google["sheet_appended"] is False
    assert google["calendar_created"] == 0
    assert client.get("/health").json()["ui_google_sync"] is False


def test_ui_organizer_writes_scrubbed_sheet_rows_and_calendar_events(
    client: TestClient, tmp_path: Any
) -> None:
    _, calendar, sheets, audit_path = _enable_ui_google(client, tmp_path)

    response = _organize(client, PII_MESSAGE)
    assert response.status_code == 200, response.text
    payload = response.json()
    google = payload["google"]
    assert google["enabled"] is True
    assert google["sheet_appended"] is True
    assert google["sheet_rows"] == 1
    assert google["calendar_created"] == 1
    assert google["event_ids"] == ["evt-ui-1"]
    assert google["carbon_gco2eq"] >= 0

    inserts = [kwargs for name, kwargs in calendar.events_resource.calls if name == "insert"]
    assert len(inserts) == 1
    body = inserts[0]["body"]
    assert "[PII_EMAIL_" in body["summary"]
    assert body["description"]
    assert body["start"]["dateTime"].startswith("2026-11-27T15:00")
    assert body["start"]["timeZone"] == "UTC"
    assert body["end"]["timeZone"] == "UTC"
    assert body["reminders"]["overrides"][0]["minutes"] == 5
    assert body["extendedProperties"]["private"]["source"] == "assistant-ui"

    appends = sheets.values_resource.append_calls
    assert len(appends) == 2
    assert appends[0]["body"]["values"][0] == ASSISTANT_TASK_HEADERS
    row = appends[1]["body"]["values"][0]
    assert "[PII_EMAIL_" in row[2]
    assert row[3].startswith("2026-11-27T15:00")
    assert float(row[6]) >= 0
    assert row[7] == payload["run_id"]

    raw = json.dumps(payload, ensure_ascii=False)
    requests = json.dumps([inserts, appends], ensure_ascii=False)
    audit_text = audit_path.read_text(encoding="utf-8")
    for text in (raw, requests, audit_text):
        assert "jean.dupont@example.com" not in text
    assert "sheets.append_assistant_tasks" in audit_text
    assert "calendar.create_assistant_event" in audit_text


def test_ui_google_respects_missing_consent(client: TestClient, tmp_path: Any) -> None:
    ctx, calendar, sheets, _ = _enable_ui_google(client, tmp_path)
    ctx.settings.google_calendar_write_consent = False
    ctx.settings.google_sheets_write_consent = False

    response = _organize(client)
    assert response.status_code == 200, response.text
    google = response.json()["google"]
    assert google["enabled"] is True
    assert google["sheet_appended"] is False
    assert google["calendar_created"] == 0
    assert any("Consentement requis" in warning for warning in google["warnings"])
    assert calendar.events_resource.calls == []
    assert sheets.values_resource.append_calls == []


def test_ui_google_missing_sheet_degrades_without_breaking_assistant(
    client: TestClient, tmp_path: Any
) -> None:
    _, calendar, sheets, _ = _enable_ui_google(client, tmp_path, sheet_id="")

    response = _organize(client)
    assert response.status_code == 200, response.text
    payload = response.json()
    google = payload["google"]
    assert google["sheet_appended"] is False
    assert google["configured"] is False
    assert any("SWL_GOOGLE_SHEET_ID" in warning for warning in google["warnings"])
    assert any("SWL_GOOGLE_SHEET_ID" in warning for warning in payload["warnings"])
    assert sheets.values_resource.append_calls == []
    assert len([call for call in calendar.events_resource.calls if call[0] == "insert"]) == 2


class _ExplodingLLM:
    async def complete_json(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the LLM must not be called for destructive intents")


def test_clear_intent_is_handled_before_the_llm(settings: Any) -> None:
    settings.llm_mode = "auto"
    planner = AssistantPlanner(settings=settings, llm=_ExplodingLLM())  # type: ignore[arg-type]

    result = planner.organize(
        "je voulais que tu accedes au sheet et tu supprimes toute les lignes",
        REFERENCE,
        "fr",
    )

    assert result.plan.action == "clear"
    assert result.plan.tasks == []
    assert result.plan.calendar == []
    assert result.plan.reminders == []
    assert result.mode == "rules"
    assert any("Intention de suppression" in warning for warning in result.warnings)


def test_ui_clear_resets_state_sheet_and_only_managed_events(
    client: TestClient, tmp_path: Any
) -> None:
    _, calendar, sheets, audit_path = _enable_ui_google(client, tmp_path)
    assert _organize(client, PII_MESSAGE).status_code == 200
    appends_before = len(sheets.values_resource.append_calls)
    inserts_before = len([call for call in calendar.events_resource.calls if call[0] == "insert"])

    sheets.values_resource.get_result = {
        "values": [["header"], ["task-1"], ["task-2"], ["task-3"]]
    }
    sheets.spreadsheet_get_result = {
        "sheets": [{"properties": {"sheetId": 9, "title": "Assistant_Projets"}}]
    }
    calendar.events_resource.list_result = {
        "items": [
            {
                "id": "evt-ui-1",
                "summary": "Tâche assistant",
                "start": {"dateTime": "2026-11-27T15:00:00Z"},
                "end": {"dateTime": "2026-11-27T15:30:00Z"},
                "extendedProperties": {
                    "private": {
                        "smart-worklife-managed": "true",
                        "source": "assistant-ui",
                    }
                },
            },
            {
                "id": "user-meeting",
                "summary": "Réunion privée",
                "start": {"dateTime": "2026-11-27T16:00:00Z"},
                "end": {"dateTime": "2026-11-27T17:00:00Z"},
            },
        ]
    }

    response = _organize(client, "supprimes toutes les lignes du sheet")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["tasks_created"] == 0
    assert payload["calendar_created"] == 0
    assert payload["reminders_created"] == 0
    assert payload["state"]["tasks"] == []
    assert payload["state"]["calendar"] == []
    assert payload["state"]["reminders"] == []
    assert any("Intention de suppression" in warning for warning in payload["warnings"])

    google = payload["google"]
    assert google["sheet_cleared"] is True
    assert google["sheet_rows_cleared"] == 3
    assert google["tables_cleared"] == 1
    assert google["calendar_deleted"] == 1
    assert google["event_ids"] == ["evt-ui-1"]

    assert len(sheets.values_resource.append_calls) == appends_before
    assert len(sheets.values_resource.clear_calls) == 2
    assert any(
        call["range"] == "'Assistant_Projets'!A2:ZZ"
        for call in sheets.values_resource.clear_calls
    )
    inserts_after = [call for call in calendar.events_resource.calls if call[0] == "insert"]
    assert len(inserts_after) == inserts_before
    deletes = [call for name, call in calendar.events_resource.calls if name == "delete"]
    assert len(deletes) == 1
    assert deletes[0]["eventId"] == "evt-ui-1"

    audit_text = audit_path.read_text(encoding="utf-8")
    assert "sheets.clear_assistant_tasks" in audit_text
    assert "sheets.clear_assistant_tables" in audit_text
    assert "calendar.clear_assistant_events" in audit_text
    state = client.get("/v1/assistant/state").json()["state"]
    assert state["tasks"] == []


class _TablesLLM:
    """Fake local LLM that designs two tables and echoes a raw PII in one cell."""

    def __init__(self) -> None:
        self.seen_user = ""

    async def complete_json(self, schema: Any, prompt: str, user: str, retries: int = 1) -> Any:
        self.seen_user = user
        assert "`tables`" in prompt
        return schema.model_validate(
            {
                "message": "J’ai créé deux tableaux : projets et risques.",
                "action": "create",
                "tasks": [],
                "calendar": [],
                "reminders": [],
                "tables": [
                    {
                        "name": "Projets",
                        "columns": ["Projet", "Statut"],
                        "rows": [["jean.dupont@example.com", "À faire"]],
                    },
                    {
                        "name": "Risques",
                        "columns": ["Risque", "Impact"],
                        "rows": [["Retard", "Élevé"], ["Absence", "Moyen"]],
                    },
                ],
            }
        )


def test_llm_designs_several_tables_in_the_same_spreadsheet(
    client: TestClient, tmp_path: Any
) -> None:
    ctx, _, sheets, _ = _enable_ui_google(client, tmp_path)
    ctx.settings.llm_mode = "auto"
    llm = _TablesLLM()
    ctx.assistant_planner.llm = llm  # type: ignore[assignment]

    response = _organize(
        client,
        "Crée un tableau des projets avec jean.dupont@example.com et un tableau des risques",
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["mode"] == "ollama"
    assert payload["tables_created"] == 2
    assert payload["tasks_created"] == 0
    assert "[PII_EMAIL_" in llm.seen_user
    assert "jean.dupont@example.com" not in llm.seen_user

    google = payload["google"]
    assert google["tables_written"] == 2
    assert [table["name"] for table in google["tables"]] == [
        "Assistant_Projets",
        "Assistant_Risques",
    ]
    assert [table["rows"] for table in google["tables"]] == [1, 2]
    assert "[PII_EMAIL_" in sheets.values_resource.update_calls[0]["body"]["values"][1][0]

    assert len(sheets.batch_update_calls[0]["body"]["requests"]) == 2
    assert sheets.values_resource.append_calls == []
    raw = json.dumps(payload, ensure_ascii=False)
    assert "jean.dupont@example.com" not in raw
