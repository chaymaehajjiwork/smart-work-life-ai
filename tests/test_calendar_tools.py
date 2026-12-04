"""Mocked Google Calendar/Sheets tests: no live credentials or network required."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from src.assistant.models import TableDraft
from src.config import Settings
from src.governance.audit_logger import AuditLogger
from src.governance.pii_scrubber import PIIGate, PIIScrubber
from src.telemetry.carbon_tracker import CarbonTracker
from src.tools.calendar_tools import (
    AssistantEventsClearInput,
    CalendarEventsInput,
    CalendarTools,
    FocusBlockInput,
    RescheduleEventInput,
    reschedule_confirmation_token,
)
from src.tools.sheets_tools import (
    AssistantTablesClearInput,
    AssistantTablesInput,
    AssistantTasksClearInput,
    CognitiveLoadLogInput,
    SheetsTools,
)


class FakeHttpError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.resp = SimpleNamespace(status_code=status)


class FakeRequest:
    def __init__(self, result: Any, errors: list[Exception] | None = None) -> None:
        self.result = result
        self.errors = list(errors or [])
        self.execute_count = 0

    def execute(self) -> Any:
        self.execute_count += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.result


class FakeEventsResource:
    def __init__(self) -> None:
        self.list_result: dict[str, Any] = {"items": []}
        self.get_result: dict[str, Any] = {}
        self.patch_result: dict[str, Any] = {}
        self.insert_result: dict[str, Any] = {}
        self.errors: dict[str, list[Exception]] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.requests: list[FakeRequest] = []

    def _request(self, name: str, result: Any, kwargs: dict[str, Any]) -> FakeRequest:
        self.calls.append((name, kwargs))
        request = FakeRequest(result, self.errors.get(name, []))
        self.requests.append(request)
        return request

    def list(self, **kwargs: Any) -> FakeRequest:
        return self._request("list", self.list_result, kwargs)

    def get(self, **kwargs: Any) -> FakeRequest:
        return self._request("get", self.get_result, kwargs)

    def patch(self, **kwargs: Any) -> FakeRequest:
        return self._request("patch", self.patch_result, kwargs)

    def insert(self, **kwargs: Any) -> FakeRequest:
        return self._request("insert", self.insert_result, kwargs)

    def delete(self, **kwargs: Any) -> FakeRequest:
        return self._request("delete", {}, kwargs)


class FakeCalendarService:
    def __init__(self) -> None:
        self.events_resource = FakeEventsResource()

    def events(self) -> FakeEventsResource:
        return self.events_resource


class FakeValuesResource:
    def __init__(self) -> None:
        self.get_result: dict[str, Any] = {"values": []}
        self.append_calls: list[dict[str, Any]] = []
        self.update_calls: list[dict[str, Any]] = []
        self.clear_calls: list[dict[str, Any]] = []
        self.errors: dict[str, list[Exception]] = {}

    def get(self, **kwargs: Any) -> FakeRequest:
        values = list(self.get_result.get("values") or [])
        if "!A2:" in str(kwargs.get("range", "")):
            values = values[1:]  # emulate Google returning only the requested data range
        return FakeRequest({"values": values}, self.errors.get("get", []))

    def append(self, **kwargs: Any) -> FakeRequest:
        self.append_calls.append(kwargs)
        return FakeRequest({"updates": {"updatedRows": 1}}, self.errors.get("append", []))

    def update(self, **kwargs: Any) -> FakeRequest:
        self.update_calls.append(kwargs)
        return FakeRequest({"updates": {"updatedRows": 1}}, self.errors.get("update", []))

    def clear(self, **kwargs: Any) -> FakeRequest:
        self.clear_calls.append(kwargs)
        return FakeRequest({}, self.errors.get("clear", []))


class FakeSheetsService:
    def __init__(self) -> None:
        self.values_resource = FakeValuesResource()
        self.spreadsheet_get_result: dict[str, Any] = {"sheets": []}
        self.batch_update_calls: list[dict[str, Any]] = []

    def spreadsheets(self) -> FakeSheetsService:
        return self

    def get(self, **kwargs: Any) -> FakeRequest:
        return FakeRequest(self.spreadsheet_get_result)

    def batchUpdate(self, **kwargs: Any) -> FakeRequest:
        self.batch_update_calls.append(kwargs)
        for request in kwargs.get("body", {}).get("requests", []):
            add = request.get("addSheet")
            if not add:
                continue
            properties = add.get("properties", {})
            self.spreadsheet_get_result.setdefault("sheets", []).append(
                {"properties": dict(properties)}
            )
        return FakeRequest({})

    def values(self) -> FakeValuesResource:
        return self.values_resource


def _tools(settings: Settings, tmp_path: Any, service: Any) -> CalendarTools:
    scrubber = PIIScrubber(settings)
    gate = PIIGate(scrubber)
    audit = AuditLogger(path=tmp_path / "audit.jsonl", settings=settings)
    return CalendarTools(
        settings,
        service=service,
        scrubber=scrubber,
        pii_gate=gate,
        audit=audit,
        carbon_tracker=CarbonTracker(settings),
    )


def test_calendar_list_retries_429_and_scrubs_events(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Any
) -> None:
    monkeypatch.setattr("src.tools.google_common.time.sleep", lambda _: None)
    service = FakeCalendarService()
    service.events_resource.errors["list"] = [FakeHttpError(429)]
    service.events_resource.list_result = {
        "items": [
            {
                "id": "evt-1",
                "summary": "Sync Jean Dupont jean.dupont@corp.fr",
                "description": "PROJ-ALPHA-42 CONFIDENTIEL",
                "start": {"dateTime": "2026-11-27T10:00:00+01:00"},
                "end": {"dateTime": "2026-11-27T11:00:00+01:00"},
                "attendees": [{"email": "marie.curie@institut.fr"}],
            }
        ]
    }
    tools = _tools(settings, tmp_path, service)

    result = asyncio.run(
        tools.get_events(
            CalendarEventsInput(
                run_id="cal-read",
                time_min=datetime(2026, 11, 27, tzinfo=timezone.utc),
                time_max=datetime(2026, 11, 28, tzinfo=timezone.utc),
            )
        )
    )

    assert result.degraded is False
    assert len(result.events) == 1
    event = result.events[0]
    assert "Jean Dupont" not in event.title
    assert "jean.dupont@corp.fr" not in event.title
    assert "PROJ-ALPHA-42" not in (event.description or "")
    assert "CONFIDENTIEL" not in (event.description or "")
    assert all("@" not in attendee for attendee in event.attendees)
    list_requests = [
        request
        for (name, _), request in zip(service.events_resource.calls, service.events_resource.requests)
        if name == "list"
    ]
    assert len(list_requests) == 1
    assert list_requests[0].execute_count == 2  # one transient HTTP 429, then success
    assert tools.audit.verify_chain()


def test_reschedule_requires_consent_and_matching_confirmation(
    settings: Settings, tmp_path: Any
) -> None:
    consent_settings = settings.model_copy(
        update={
            "google_calendar_write_consent": True,
            "google_require_explicit_confirmation": True,
        }
    )
    service = FakeCalendarService()
    service.events_resource.get_result = {
        "id": "evt-move",
        "summary": "Weekly sync",
        "start": {"dateTime": "2026-11-27T15:00:00+01:00"},
        "end": {"dateTime": "2026-11-27T16:00:00+01:00"},
    }
    tools = _tools(consent_settings, tmp_path, service)
    payload = RescheduleEventInput(
        run_id="cal-move",
        event_id="evt-move",
        new_start=datetime(2026, 11, 27, 14, 0, tzinfo=timezone.utc),
    )
    expected = reschedule_confirmation_token(payload, consent_settings)

    denied = asyncio.run(tools.reschedule_event(payload))
    assert denied.applied is False
    assert denied.requires_confirmation is True
    assert denied.confirmation_token == expected
    assert not [name for name, _ in service.events_resource.calls if name == "patch"]

    approved = asyncio.run(
        tools.reschedule_event(payload.model_copy(update={"consent": True, "confirmation_token": expected}))
    )
    assert approved.applied is True
    assert approved.new_end is not None
    assert approved.new_end - approved.new_start == timedelta(hours=1)
    patch_calls = [kwargs for name, kwargs in service.events_resource.calls if name == "patch"]
    assert len(patch_calls) == 1
    assert patch_calls[0]["body"]["start"]["dateTime"].startswith("2026-11-27T14:00:00")
    assert tools.audit.verify_chain()


def test_focus_block_requires_consent_then_inserts_protected_window(
    settings: Settings, tmp_path: Any
) -> None:
    consent_settings = settings.model_copy(
        update={
            "google_calendar_write_consent": True,
            "google_deep_work_consent": True,
            "google_rest_window_consent": True,
        }
    )
    service = FakeCalendarService()
    service.events_resource.insert_result = {"id": "focus-1"}
    tools = _tools(consent_settings, tmp_path, service)
    payload = FocusBlockInput(
        run_id="cal-focus",
        start=datetime(2026, 11, 27, 9, 0, tzinfo=timezone.utc),
        end=datetime(2026, 11, 27, 10, 30, tzinfo=timezone.utc),
        kind="deep_work",
        title="Deep Work — Protected",
        consent=True,
    )

    blocked = asyncio.run(tools.create_focus_block(payload.model_copy(update={"consent": False})))
    assert blocked.created is False
    assert blocked.consent_required is True

    created = asyncio.run(tools.create_focus_block(payload))
    assert created.created is True
    assert created.event_id == "focus-1"
    inserts = [kwargs for name, kwargs in service.events_resource.calls if name == "insert"]
    assert len(inserts) == 1
    body = inserts[0]["body"]
    assert body["visibility"] == "private"
    assert body["extendedProperties"]["private"]["kind"] == "deep_work"
    assert tools.audit.verify_chain()


def test_sheets_append_contains_timestamp_score_action_and_carbon(
    settings: Settings, tmp_path: Any
) -> None:
    consent_settings = settings.model_copy(
        update={"google_sheets_write_consent": True, "google_sheet_id": "sheet-demo"}
    )
    service = FakeSheetsService()
    scrubber = PIIScrubber(consent_settings)
    gate = PIIGate(scrubber)
    audit = AuditLogger(path=tmp_path / "audit-sheets.jsonl", settings=consent_settings)
    sheets = SheetsTools(
        consent_settings,
        service=service,
        scrubber=scrubber,
        pii_gate=gate,
        audit=audit,
        carbon_tracker=CarbonTracker(consent_settings),
    )
    payload = CognitiveLoadLogInput(
        run_id="sheet-log",
        entity_id="employee-pseudonym-42",
        workload_score=73.5,
        action_taken="Déplacement approuvé pour Jean Dupont",
        gco2eq=0.001234,
        consent=True,
    )

    result = asyncio.run(sheets.log_cognitive_load(payload))

    assert result.appended is True
    assert result.pii_masked >= 1
    rows = [call["body"]["values"][0] for call in service.values_resource.append_calls]
    data_row = rows[-1]
    assert data_row[2] == "73.50"
    assert data_row[4] == "0.001234"
    assert "Jean Dupont" not in " ".join(data_row)
    assert datetime.fromisoformat(data_row[0]).tzinfo is not None
    assert audit.verify_chain()


def test_sheets_clear_preserves_header_and_counts_data_rows(
    settings: Settings, tmp_path: Any
) -> None:
    consent_settings = settings.model_copy(
        update={"google_sheets_write_consent": True, "google_sheet_id": "sheet-demo"}
    )
    service = FakeSheetsService()
    service.values_resource.get_result = {
        "values": [["header"], ["task-1"], ["task-2"], ["task-3"]]
    }
    sheets = SheetsTools(consent_settings, service=service)

    result = asyncio.run(
        sheets.clear_assistant_tasks(
            AssistantTasksClearInput(run_id="sheet-clear", consent=True)
        )
    )

    assert result.cleared is True
    assert result.rows_cleared == 3
    assert result.carbon_gco2eq >= 0
    assert len(service.values_resource.clear_calls) == 1
    assert service.values_resource.clear_calls[0]["range"] == "AssistantTasks!A2:H"


def test_calendar_clear_deletes_only_assistant_managed_events(
    settings: Settings, tmp_path: Any
) -> None:
    consent_settings = settings.model_copy(update={"google_calendar_write_consent": True})
    service = FakeCalendarService()
    service.events_resource.list_result = {
        "items": [
            {
                "id": "assistant-1",
                "summary": "Tâche assistant",
                "start": {"dateTime": "2026-11-28T10:00:00Z"},
                "end": {"dateTime": "2026-11-28T10:30:00Z"},
                "extendedProperties": {
                    "private": {
                        "smart-worklife-managed": "true",
                        "source": "assistant-ui",
                    }
                },
            },
            {
                "id": "user-1",
                "summary": "Réunion privée",
                "start": {"dateTime": "2026-11-28T11:00:00Z"},
                "end": {"dateTime": "2026-11-28T12:00:00Z"},
            },
            {
                "id": "focus-1",
                "summary": "Deep Work",
                "start": {"dateTime": "2026-11-28T13:00:00Z"},
                "end": {"dateTime": "2026-11-28T14:00:00Z"},
                "extendedProperties": {
                    "private": {"smart-worklife-managed": "true", "kind": "deep_work"}
                },
            },
        ]
    }
    tools = _tools(consent_settings, tmp_path, service)

    result = asyncio.run(
        tools.clear_assistant_events(AssistantEventsClearInput(run_id="cal-clear", consent=True))
    )

    assert result.deleted == 1
    assert result.event_ids == ["assistant-1"]
    assert result.skipped == 2
    deletes = [kwargs for name, kwargs in service.events_resource.calls if name == "delete"]
    assert len(deletes) == 1
    assert deletes[0]["eventId"] == "assistant-1"


def test_sheets_writes_several_model_designed_tables_without_touching_user_tabs(
    settings: Settings, tmp_path: Any
) -> None:
    consent_settings = settings.model_copy(
        update={"google_sheets_write_consent": True, "google_sheet_id": "sheet-demo"}
    )
    service = FakeSheetsService()
    service.spreadsheet_get_result = {
        "sheets": [
            {"properties": {"sheetId": 1, "title": "Mes notes"}},
            {"properties": {"sheetId": 2, "title": "Assistant_Ancien"}},
        ]
    }
    scrubber = PIIScrubber(consent_settings)
    gate = PIIGate(scrubber)
    audit = AuditLogger(path=tmp_path / "audit-tables.jsonl", settings=consent_settings)
    sheets = SheetsTools(
        consent_settings,
        service=service,
        scrubber=scrubber,
        pii_gate=gate,
        audit=audit,
        carbon_tracker=CarbonTracker(consent_settings),
    )
    payload = AssistantTablesInput(
        run_id="tables-1",
        tables=[
            TableDraft(
                name="Projets/2026",
                columns=["Projet", "Statut"],
                rows=[["Alpha", "En cours"], ["jean.dupont@example.com", "À faire"]],
            ),
            TableDraft(
                name="Risques",
                columns=["Risque", "Impact"],
                rows=[["Retard", "Élevé"]],
            ),
        ],
        consent=True,
    )

    result = asyncio.run(sheets.write_assistant_tables(payload))

    assert result.written is True
    assert [table.name for table in result.tables] == ["Assistant_Projets 2026", "Assistant_Risques"]
    assert result.pii_masked >= 1
    assert len(service.batch_update_calls) == 1
    added = [
        request["addSheet"]["properties"]["title"]
        for request in service.batch_update_calls[0]["body"]["requests"]
    ]
    assert added == ["Assistant_Projets 2026", "Assistant_Risques"]
    assert len(service.values_resource.update_calls) == 2
    assert [call["range"] for call in service.values_resource.update_calls] == [
        "'Assistant_Projets 2026'!A1",
        "'Assistant_Risques'!A1",
    ]
    first_values = service.values_resource.update_calls[0]["body"]["values"]
    assert first_values[0] == ["Projet", "Statut"]
    assert "[PII_EMAIL_" in first_values[2][0]
    all_requests = json.dumps(
        [service.batch_update_calls, service.values_resource.clear_calls, service.values_resource.update_calls],
        ensure_ascii=False,
    )
    assert "jean.dupont@example.com" not in all_requests
    assert "Mes notes" not in all_requests
    assert "Assistant_Ancien" not in all_requests
    assert audit.verify_chain()


def test_sheets_clear_only_assistant_managed_table_rows(settings: Settings, tmp_path: Any) -> None:
    consent_settings = settings.model_copy(
        update={"google_sheets_write_consent": True, "google_sheet_id": "sheet-demo"}
    )
    service = FakeSheetsService()
    service.spreadsheet_get_result = {
        "sheets": [
            {"properties": {"sheetId": 1, "title": "Mes notes"}},
            {"properties": {"sheetId": 2, "title": "Assistant_Projets"}},
        ]
    }
    service.values_resource.get_result = {
        "values": [["Projet", "Statut"], ["Alpha", "En cours"], ["Beta", "À faire"]]
    }
    sheets = SheetsTools(consent_settings, service=service)

    result = asyncio.run(
        sheets.clear_assistant_tables(
            AssistantTablesClearInput(run_id="tables-clear", consent=True)
        )
    )

    assert result.cleared is True
    assert result.tables_cleared == 1
    assert result.rows_cleared == 2
    assert [call["range"] for call in service.values_resource.clear_calls] == [
        "'Assistant_Projets'!A2:ZZ"
    ]
