"""Google Sheets tools for auditable cognitive-load and wellbeing logging.

Each append writes a timestamp, a pseudonymous entity, the workload score, the action
taken and the measured/estimated ``gCO2eq`` cost of that action. All free text is
scrubbed before it leaves the process; only OAuth tokens and sheet IDs are read from
configuration.
"""

from __future__ import annotations

import re
import threading
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

from pydantic import Field

from src.assistant.models import TableDraft
from src.config import Settings, get_settings
from src.domain import StrictModel
from src.governance.audit_logger import AuditActor, AuditLogger, canonical_digest
from src.governance.pii_scrubber import PIIGate, PIILeakError, PIIScrubber
from src.observability import get_logger, log_event
from src.telemetry.carbon_tracker import CarbonTracker
from src.tools.google_common import (
    GoogleConfigurationError,
    GoogleCredentialsProvider,
    GoogleToolError,
    retry_async,
    tool,
)

logger = get_logger(__name__)

COGNITIVE_HEADERS = [
    "timestamp_utc",
    "entity_pseudonym",
    "workload_score",
    "action_taken",
    "gCO2eq",
    "run_id",
]
WELLBEING_HEADERS = [
    "timestamp_utc",
    "entity_pseudonym",
    "sleep_hours",
    "focus_minutes",
    "interruptions",
    "mood",
    "hrv_ms",
    "gCO2eq",
]
ASSISTANT_TASK_HEADERS = [
    "timestamp_utc",
    "entity_pseudonym",
    "task",
    "due_at",
    "duration_min",
    "status",
    "gCO2eq",
    "run_id",
]
# Only tabs carrying this marker may be replaced/cleared by the assistant. User tabs,
# including the pre-existing CognitiveLoad and Wellbeing tabs, are never touched.
ASSISTANT_TABLE_PREFIX = "Assistant_"
_INVALID_TAB_CHARS_RE = re.compile(r"[\\/?*\[\]:]")


class CognitiveLoadLogInput(StrictModel):
    run_id: str = Field(min_length=1, max_length=128)
    entity_id: str = Field(min_length=1, max_length=128)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    workload_score: float = Field(ge=0, le=100)
    action_taken: str = Field(min_length=1, max_length=512)
    gco2eq: float = Field(ge=0, le=1_000_000)
    spreadsheet_id: str | None = Field(default=None, max_length=256)
    sheet_range: str | None = Field(default=None, max_length=256)
    consent: bool = False
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class WellbeingMetricsInput(StrictModel):
    run_id: str = Field(min_length=1, max_length=128)
    entity_id: str = Field(min_length=1, max_length=128)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    sleep_hours: float = Field(ge=0, le=24)
    focus_minutes: float = Field(ge=0, le=1440)
    interruptions: float = Field(ge=0, le=10000)
    mood: float = Field(ge=1, le=5)
    hrv_ms: float = Field(ge=0, le=300)
    gco2eq: float = Field(ge=0, le=1_000_000)
    spreadsheet_id: str | None = Field(default=None, max_length=256)
    sheet_range: str | None = Field(default=None, max_length=256)
    consent: bool = False


class AssistantTaskRow(StrictModel):
    title: str = Field(min_length=1, max_length=200)
    due_at: datetime | None = None
    duration_minutes: float = Field(ge=0, le=480)
    status: str = Field(default="todo", max_length=16)


class AssistantTasksInput(StrictModel):
    run_id: str = Field(min_length=1, max_length=128)
    entity_id: str = Field(min_length=1, max_length=128)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    tasks: list[AssistantTaskRow] = Field(default_factory=list, max_length=50)
    gco2eq: float = Field(ge=0, le=1_000_000)
    spreadsheet_id: str | None = Field(default=None, max_length=256)
    sheet_range: str | None = Field(default=None, max_length=256)
    consent: bool = False


class AssistantTasksOutput(StrictModel):
    run_id: str
    appended: bool = False
    spreadsheet_id: str | None = None
    sheet_range: str | None = None
    rows: list[list[str]] = Field(default_factory=list)
    pii_masked: int = Field(default=0, ge=0)
    consent_required: bool = False
    degraded: bool = False
    warnings: list[str] = Field(default_factory=list)
    carbon_gco2eq: float = Field(default=0.0, ge=0)


class AssistantTasksClearInput(StrictModel):
    run_id: str = Field(min_length=1, max_length=128)
    spreadsheet_id: str | None = Field(default=None, max_length=256)
    sheet_range: str | None = Field(default=None, max_length=256)
    consent: bool = False


class AssistantTasksClearOutput(StrictModel):
    run_id: str
    cleared: bool = False
    spreadsheet_id: str | None = None
    sheet_range: str | None = None
    rows_cleared: int = Field(default=0, ge=0)
    consent_required: bool = False
    degraded: bool = False
    warnings: list[str] = Field(default_factory=list)
    carbon_gco2eq: float = Field(default=0.0, ge=0)


class AssistantTablesInput(StrictModel):
    run_id: str = Field(min_length=1, max_length=128)
    tables: list[TableDraft] = Field(min_length=1, max_length=6)
    spreadsheet_id: str | None = Field(default=None, max_length=256)
    consent: bool = False


class AssistantTableInfo(StrictModel):
    name: str = Field(max_length=100)
    columns: int = Field(ge=1, le=12)
    rows: int = Field(ge=0, le=30)


class AssistantTablesOutput(StrictModel):
    run_id: str
    written: bool = False
    spreadsheet_id: str | None = None
    tables: list[AssistantTableInfo] = Field(default_factory=list)
    pii_masked: int = Field(default=0, ge=0)
    consent_required: bool = False
    degraded: bool = False
    warnings: list[str] = Field(default_factory=list)
    carbon_gco2eq: float = Field(default=0.0, ge=0)


class AssistantTablesClearInput(StrictModel):
    run_id: str = Field(min_length=1, max_length=128)
    spreadsheet_id: str | None = Field(default=None, max_length=256)
    consent: bool = False


class AssistantTablesClearOutput(StrictModel):
    run_id: str
    cleared: bool = False
    spreadsheet_id: str | None = None
    tables_cleared: int = Field(default=0, ge=0)
    rows_cleared: int = Field(default=0, ge=0)
    consent_required: bool = False
    degraded: bool = False
    warnings: list[str] = Field(default_factory=list)
    carbon_gco2eq: float = Field(default=0.0, ge=0)


class SheetsAppendOutput(StrictModel):
    run_id: str
    appended: bool = False
    spreadsheet_id: str | None = None
    sheet_range: str | None = None
    row: list[str] = Field(default_factory=list)
    pii_masked: int = Field(default=0, ge=0)
    consent_required: bool = False
    warnings: list[str] = Field(default_factory=list)
    degraded: bool = False
    carbon_gco2eq: float = Field(default=0.0, ge=0)


class SheetsTools:
    """Google Sheets client with explicit consent and deterministic mocked tests."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        service: Any | None = None,
        credentials_provider: Any | None = None,
        scrubber: PIIScrubber | None = None,
        pii_gate: PIIGate | None = None,
        audit: AuditLogger | None = None,
        carbon_tracker: CarbonTracker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._service = service
        self._credentials = credentials_provider or GoogleCredentialsProvider(self.settings)
        self.scrubber = scrubber or PIIScrubber(self.settings)
        self.pii_gate = pii_gate or PIIGate(self.scrubber)
        self.audit = audit or AuditLogger(settings=self.settings)
        self.carbon = carbon_tracker or CarbonTracker(self.settings)
        self._lock = threading.RLock()
        self._header_checked: set[tuple[str, str]] = set()
        self._service_injected = service is not None

    def invalidate(self) -> None:
        """Drop cached service/header state after credentials or the sheet change."""

        with self._lock:
            if not self._service_injected:
                self._service = None
            self._header_checked.clear()

    # -- internals --------------------------------------------------------------

    def _service_instance(self) -> Any:
        if self._service is not None:
            return self._service
        with self._lock:
            if self._service is None:
                self._service = self._credentials.build_service("sheets", "v4")
            return self._service

    def _scrub(self, value: str, field: str) -> tuple[str, int]:
        result = self.scrubber.scrub_text(value)
        if not result.safe:
            raise PIILeakError(f"Google Sheets field {field} failed PII verification")
        self.pii_gate.assert_clean(result)
        return result.text, len(result.detections)

    def _carbon_delta(self, start: int) -> float:
        return round(sum(r.emissions_gco2eq for r in self.carbon.records[start:]), 6)

    async def _execute(self, request: Any, tool_name: str, run_id: str) -> Any:
        return await retry_async(
            request.execute,
            settings=self.settings,
            tool_name=tool_name,
            run_id=run_id,
        )

    def _target(self, spreadsheet_id: str | None, sheet_range: str | None, default_range: str) -> tuple[str, str]:
        resolved_id = spreadsheet_id or self.settings.google_sheet_id
        if not resolved_id:
            raise GoogleConfigurationError(
                "SWL_GOOGLE_SHEET_ID is not configured and no spreadsheet_id was supplied"
            )
        return resolved_id, sheet_range or default_range

    @staticmethod
    def _data_range(sheet_range: str) -> str:
        """Turn ``Sheet!A1:H1`` into ``Sheet!A2:H`` so the header survives a clear."""
        match = re.fullmatch(r"('?[^!]+'?)!([A-Z]+)\d+:([A-Z]+)\d+", sheet_range)
        if not match:
            return sheet_range
        return f"{match.group(1)}!{match.group(2)}2:{match.group(3)}"

    @staticmethod
    def _table_title(name: str, used: set[str]) -> str:
        """Return a unique, Google-safe tab title in the assistant-managed namespace."""
        cleaned = " ".join(name.split())
        cleaned = _INVALID_TAB_CHARS_RE.sub(" ", cleaned).strip(" '")[:64] or "Table"
        if not cleaned.lower().startswith(ASSISTANT_TABLE_PREFIX.lower()):
            cleaned = f"{ASSISTANT_TABLE_PREFIX}{cleaned}"
        base = cleaned[:100]
        title = base
        suffix = 2
        while title.lower() in used:
            tail = f"-{suffix}"
            title = f"{base[: 100 - len(tail)]}{tail}"
            suffix += 1
        used.add(title.lower())
        return title

    @staticmethod
    def _quoted_title(title: str) -> str:
        return f"'{title.replace(chr(39), chr(39) * 2)}'"

    async def _managed_titles(self, service: Any, spreadsheet_id: str, run_id: str) -> dict[str, Any]:
        """Read tab metadata, returning only assistant-managed titles and their properties."""
        request = service.spreadsheets().get(
            spreadsheetId=spreadsheet_id,
            fields="sheets.properties.sheetId,sheets.properties.title",
        )
        response = await self._execute(
            request, "sheets.assistant_tables.metadata", run_id
        )
        managed: dict[str, Any] = {}
        for sheet in (response or {}).get("sheets") or []:
            properties = sheet.get("properties") or {}
            title = str(properties.get("title") or "")
            if title.lower().startswith(ASSISTANT_TABLE_PREFIX.lower()):
                managed[title.lower()] = properties
        return managed

    def _actor(self) -> AuditActor:
        return AuditActor(kind="tool", id="google-sheets")

    def _audit(
        self,
        *,
        run_id: str,
        action: str,
        decision: Any,
        reason: str,
        metadata: dict[str, str | int | float | bool | None],
        carbon_gco2eq: float,
        row: list[str] | None = None,
    ) -> None:
        try:
            self.audit.record(
                run_id=run_id,
                actor=self._actor(),
                action=action,
                resource="google://sheets",
                decision=decision,
                reason=reason,
                metadata=metadata,
                carbon_gco2eq=carbon_gco2eq,
                output_payload={"row_sha256": canonical_digest(row)} if row else None,
            )
        except Exception as exc:  # pragma: no cover - observability isolation
            log_event(logger, "audit.write_failed", level=30, tool=action, error=str(exc))

    async def _ensure_header(
        self,
        service: Any,
        spreadsheet_id: str,
        sheet_range: str,
        headers: list[str],
        run_id: str,
        tool_name: str,
    ) -> list[str]:
        key = (spreadsheet_id, sheet_range)
        with self._lock:
            if key in self._header_checked:
                return []
            self._header_checked.add(key)
        warnings: list[str] = []
        try:
            get_request = service.spreadsheets().values().get(
                spreadsheetId=spreadsheet_id,
                range=sheet_range,
            )
            response = await self._execute(get_request, f"{tool_name}.header", run_id)
            values = (response or {}).get("values") or []
            if not values:
                append_request = service.spreadsheets().values().append(
                    spreadsheetId=spreadsheet_id,
                    range=sheet_range,
                    valueInputOption="RAW",
                    insertDataOption="INSERT_ROWS",
                    body={"values": [headers]},
                )
                await self._execute(append_request, f"{tool_name}.header.write", run_id)
        except GoogleToolError as exc:
            warnings.append(f"Header verification degraded: {type(exc).__name__}: {exc}")
        return warnings

    # -- public tool implementations -------------------------------------------

    async def log_cognitive_load(self, payload: CognitiveLoadLogInput) -> SheetsAppendOutput:
        """Append one workload/action/carbon row, subject to Sheets consent."""
        carbon_start = len(self.carbon.records)
        try:
            spreadsheet_id, sheet_range = self._target(
                payload.spreadsheet_id, payload.sheet_range, self.settings.google_sheet_log_range
            )
        except GoogleConfigurationError as exc:
            self._audit(
                run_id=payload.run_id,
                action="sheets.log_cognitive_load",
                decision="denied",
                reason=str(exc),
                metadata={},
                carbon_gco2eq=0.0,
            )
            raise

        if not self.settings.google_sheets_write_consent or not payload.consent:
            self._audit(
                run_id=payload.run_id,
                action="sheets.log_cognitive_load",
                decision="denied",
                reason="sheets write consent not granted",
                metadata={"spreadsheet_id": spreadsheet_id},
                carbon_gco2eq=0.0,
            )
            return SheetsAppendOutput(
                run_id=payload.run_id,
                spreadsheet_id=spreadsheet_id,
                sheet_range=sheet_range,
                consent_required=True,
                warnings=["Consentement requis pour écrire dans Google Sheets."],
            )

        masked = 0
        try:
            entity, count = self._scrub(payload.entity_id, "entity_id")
            masked += count
            action, count = self._scrub(payload.action_taken, "action_taken")
            masked += count
            row = [
                payload.timestamp.isoformat(),
                entity,
                f"{payload.workload_score:.2f}",
                action,
                f"{payload.gco2eq:.6f}",
                payload.run_id,
            ]
            service = self._service_instance()
            warnings = await self._ensure_header(
                service, spreadsheet_id, sheet_range, COGNITIVE_HEADERS, payload.run_id, "sheets.log_cognitive_load"
            )
            request = service.spreadsheets().values().append(
                spreadsheetId=spreadsheet_id,
                range=sheet_range,
                valueInputOption="RAW",
                insertDataOption="INSERT_ROWS",
                body={"values": [row]},
            )
            response = await self._execute(request, "sheets.log_cognitive_load", payload.run_id)
            carbon = self._carbon_delta(carbon_start)
            self._audit(
                run_id=payload.run_id,
                action="sheets.log_cognitive_load",
                decision="executed",
                reason="cognitive load row appended",
                metadata={
                    "spreadsheet_id": spreadsheet_id,
                    "sheet_range": sheet_range,
                    "pii_masked": masked,
                    "updated_rows": (response or {}).get("updates", {}).get("updatedRows", 1),
                },
                carbon_gco2eq=carbon,
                row=row,
            )
            return SheetsAppendOutput(
                run_id=payload.run_id,
                appended=True,
                spreadsheet_id=spreadsheet_id,
                sheet_range=sheet_range,
                row=row,
                pii_masked=masked,
                warnings=warnings,
                carbon_gco2eq=carbon,
            )
        except (GoogleToolError, PIILeakError) as exc:
            carbon = self._carbon_delta(carbon_start)
            warning = f"Sheets append degraded safely: {type(exc).__name__}: {exc}"
            self._audit(
                run_id=payload.run_id,
                action="sheets.log_cognitive_load",
                decision="failed",
                reason=warning,
                metadata={"spreadsheet_id": spreadsheet_id},
                carbon_gco2eq=carbon,
            )
            return SheetsAppendOutput(
                run_id=payload.run_id,
                spreadsheet_id=spreadsheet_id,
                sheet_range=sheet_range,
                warnings=[warning],
                degraded=True,
                carbon_gco2eq=carbon,
            )

    async def append_wellbeing_metrics(self, payload: WellbeingMetricsInput) -> SheetsAppendOutput:
        """Append wellbeing signals with their measured/estimated carbon cost."""
        carbon_start = len(self.carbon.records)
        try:
            spreadsheet_id, sheet_range = self._target(
                payload.spreadsheet_id, payload.sheet_range, self.settings.google_sheet_wellbeing_range
            )
        except GoogleConfigurationError as exc:
            self._audit(
                run_id=payload.run_id,
                action="sheets.append_wellbeing_metrics",
                decision="denied",
                reason=str(exc),
                metadata={},
                carbon_gco2eq=0.0,
            )
            raise

        if not self.settings.google_sheets_write_consent or not payload.consent:
            self._audit(
                run_id=payload.run_id,
                action="sheets.append_wellbeing_metrics",
                decision="denied",
                reason="sheets write consent not granted",
                metadata={"spreadsheet_id": spreadsheet_id},
                carbon_gco2eq=0.0,
            )
            return SheetsAppendOutput(
                run_id=payload.run_id,
                spreadsheet_id=spreadsheet_id,
                sheet_range=sheet_range,
                consent_required=True,
                warnings=["Consentement requis pour écrire les métriques de bien-être."],
            )

        masked = 0
        try:
            entity, count = self._scrub(payload.entity_id, "entity_id")
            masked += count
            row = [
                payload.timestamp.isoformat(),
                entity,
                f"{payload.sleep_hours:.2f}",
                f"{payload.focus_minutes:.1f}",
                f"{payload.interruptions:.1f}",
                f"{payload.mood:.2f}",
                f"{payload.hrv_ms:.1f}",
                f"{payload.gco2eq:.6f}",
            ]
            service = self._service_instance()
            warnings = await self._ensure_header(
                service,
                spreadsheet_id,
                sheet_range,
                WELLBEING_HEADERS,
                payload.run_id,
                "sheets.append_wellbeing_metrics",
            )
            request = service.spreadsheets().values().append(
                spreadsheetId=spreadsheet_id,
                range=sheet_range,
                valueInputOption="RAW",
                insertDataOption="INSERT_ROWS",
                body={"values": [row]},
            )
            await self._execute(request, "sheets.append_wellbeing_metrics", payload.run_id)
            carbon = self._carbon_delta(carbon_start)
            self._audit(
                run_id=payload.run_id,
                action="sheets.append_wellbeing_metrics",
                decision="executed",
                reason="wellbeing row appended",
                metadata={
                    "spreadsheet_id": spreadsheet_id,
                    "sheet_range": sheet_range,
                    "pii_masked": masked,
                },
                carbon_gco2eq=carbon,
                row=row,
            )
            return SheetsAppendOutput(
                run_id=payload.run_id,
                appended=True,
                spreadsheet_id=spreadsheet_id,
                sheet_range=sheet_range,
                row=row,
                pii_masked=masked,
                warnings=warnings,
                carbon_gco2eq=carbon,
            )
        except (GoogleToolError, PIILeakError) as exc:
            carbon = self._carbon_delta(carbon_start)
            warning = f"Sheets append degraded safely: {type(exc).__name__}: {exc}"
            self._audit(
                run_id=payload.run_id,
                action="sheets.append_wellbeing_metrics",
                decision="failed",
                reason=warning,
                metadata={"spreadsheet_id": spreadsheet_id},
                carbon_gco2eq=carbon,
            )
            return SheetsAppendOutput(
                run_id=payload.run_id,
                spreadsheet_id=spreadsheet_id,
                sheet_range=sheet_range,
                warnings=[warning],
                degraded=True,
                carbon_gco2eq=carbon,
            )

    async def append_assistant_tasks(self, payload: AssistantTasksInput) -> AssistantTasksOutput:
        """Append one scrubbed row per assistant task; the Organiser click is consent."""
        carbon_start = len(self.carbon.records)
        try:
            spreadsheet_id, sheet_range = self._target(
                payload.spreadsheet_id,
                payload.sheet_range,
                self.settings.google_sheet_assistant_tasks_range,
            )
        except GoogleConfigurationError as exc:
            self._audit(
                run_id=payload.run_id,
                action="sheets.append_assistant_tasks",
                decision="denied",
                reason=str(exc),
                metadata={},
                carbon_gco2eq=0.0,
            )
            raise

        if not self.settings.google_sheets_write_consent or not payload.consent:
            self._audit(
                run_id=payload.run_id,
                action="sheets.append_assistant_tasks",
                decision="denied",
                reason="sheets write consent not granted",
                metadata={"spreadsheet_id": spreadsheet_id},
                carbon_gco2eq=0.0,
            )
            return AssistantTasksOutput(
                run_id=payload.run_id,
                spreadsheet_id=spreadsheet_id,
                sheet_range=sheet_range,
                consent_required=True,
                warnings=["Consentement requis pour écrire dans Google Sheets."],
            )

        masked = 0
        try:
            entity, count = self._scrub(payload.entity_id, "entity_id")
            masked += count
            rows: list[list[str]] = []
            for task in payload.tasks:
                title, count = self._scrub(task.title, "task")
                masked += count
                rows.append(
                    [
                        payload.timestamp.isoformat(),
                        entity,
                        title,
                        task.due_at.isoformat() if task.due_at else "",
                        f"{task.duration_minutes:.0f}",
                        task.status,
                        f"{payload.gco2eq:.6f}",
                        payload.run_id,
                    ]
                )
            if not rows:
                return AssistantTasksOutput(
                    run_id=payload.run_id,
                    spreadsheet_id=spreadsheet_id,
                    sheet_range=sheet_range,
                    warnings=["Aucune tâche à écrire dans Google Sheets."],
                )
            service = self._service_instance()
            warnings = await self._ensure_header(
                service,
                spreadsheet_id,
                sheet_range,
                ASSISTANT_TASK_HEADERS,
                payload.run_id,
                "sheets.append_assistant_tasks",
            )
            request = service.spreadsheets().values().append(
                spreadsheetId=spreadsheet_id,
                range=sheet_range,
                valueInputOption="RAW",
                insertDataOption="INSERT_ROWS",
                body={"values": rows},
            )
            await self._execute(request, "sheets.append_assistant_tasks", payload.run_id)
            carbon = self._carbon_delta(carbon_start)
            self._audit(
                run_id=payload.run_id,
                action="sheets.append_assistant_tasks",
                decision="executed",
                reason="assistant task rows appended",
                metadata={
                    "spreadsheet_id": spreadsheet_id,
                    "sheet_range": sheet_range,
                    "rows": len(rows),
                    "pii_masked": masked,
                },
                carbon_gco2eq=carbon,
                row=rows[0],
            )
            return AssistantTasksOutput(
                run_id=payload.run_id,
                appended=True,
                spreadsheet_id=spreadsheet_id,
                sheet_range=sheet_range,
                rows=rows,
                pii_masked=masked,
                warnings=warnings,
                carbon_gco2eq=carbon,
            )
        except (GoogleToolError, PIILeakError) as exc:
            carbon = self._carbon_delta(carbon_start)
            warning = self.scrubber.scrub_text(
                f"Google Sheets indisponible: {type(exc).__name__}: {exc}"
            ).text
            self._audit(
                run_id=payload.run_id,
                action="sheets.append_assistant_tasks",
                decision="failed",
                reason=warning,
                metadata={"spreadsheet_id": spreadsheet_id},
                carbon_gco2eq=carbon,
            )
            return AssistantTasksOutput(
                run_id=payload.run_id,
                spreadsheet_id=spreadsheet_id,
                sheet_range=sheet_range,
                warnings=[warning],
                degraded=True,
                carbon_gco2eq=carbon,
            )

    async def clear_assistant_tasks(self, payload: AssistantTasksClearInput) -> AssistantTasksClearOutput:
        """Delete assistant-managed data rows only, keeping the header row intact."""
        carbon_start = len(self.carbon.records)
        try:
            spreadsheet_id, sheet_range = self._target(
                payload.spreadsheet_id,
                payload.sheet_range,
                self.settings.google_sheet_assistant_tasks_range,
            )
        except GoogleConfigurationError as exc:
            self._audit(
                run_id=payload.run_id,
                action="sheets.clear_assistant_tasks",
                decision="denied",
                reason=str(exc),
                metadata={},
                carbon_gco2eq=0.0,
            )
            raise

        if not self.settings.google_sheets_write_consent or not payload.consent:
            self._audit(
                run_id=payload.run_id,
                action="sheets.clear_assistant_tasks",
                decision="denied",
                reason="sheets write consent not granted",
                metadata={"spreadsheet_id": spreadsheet_id},
                carbon_gco2eq=0.0,
            )
            return AssistantTasksClearOutput(
                run_id=payload.run_id,
                spreadsheet_id=spreadsheet_id,
                sheet_range=sheet_range,
                consent_required=True,
                warnings=["Consentement requis pour vider Google Sheets."],
            )

        data_range = self._data_range(sheet_range)
        try:
            service = self._service_instance()
            get_request = service.spreadsheets().values().get(
                spreadsheetId=spreadsheet_id,
                range=data_range,
            )
            response = await self._execute(
                get_request, "sheets.clear_assistant_tasks.read", payload.run_id
            )
            rows_cleared = len((response or {}).get("values") or [])
            clear_request = service.spreadsheets().values().clear(
                spreadsheetId=spreadsheet_id,
                range=data_range,
                body={},
            )
            await self._execute(clear_request, "sheets.clear_assistant_tasks", payload.run_id)
            carbon = self._carbon_delta(carbon_start)
            self._audit(
                run_id=payload.run_id,
                action="sheets.clear_assistant_tasks",
                decision="executed",
                reason="assistant task rows cleared, header preserved",
                metadata={
                    "spreadsheet_id": spreadsheet_id,
                    "sheet_range": sheet_range,
                    "rows_cleared": rows_cleared,
                },
                carbon_gco2eq=carbon,
            )
            return AssistantTasksClearOutput(
                run_id=payload.run_id,
                cleared=True,
                spreadsheet_id=spreadsheet_id,
                sheet_range=sheet_range,
                rows_cleared=rows_cleared,
                carbon_gco2eq=carbon,
            )
        except (GoogleToolError, PIILeakError) as exc:
            carbon = self._carbon_delta(carbon_start)
            warning = self.scrubber.scrub_text(
                f"Google Sheets indisponible: {type(exc).__name__}: {exc}"
            ).text
            self._audit(
                run_id=payload.run_id,
                action="sheets.clear_assistant_tasks",
                decision="failed",
                reason=warning,
                metadata={"spreadsheet_id": spreadsheet_id},
                carbon_gco2eq=carbon,
            )
            return AssistantTasksClearOutput(
                run_id=payload.run_id,
                spreadsheet_id=spreadsheet_id,
                sheet_range=sheet_range,
                warnings=[warning],
                degraded=True,
                carbon_gco2eq=carbon,
            )

    async def write_assistant_tables(self, payload: AssistantTablesInput) -> AssistantTablesOutput:
        """Create or replace model-designed tabs in the same assistant spreadsheet."""
        carbon_start = len(self.carbon.records)
        try:
            spreadsheet_id, _ = self._target(
                payload.spreadsheet_id, None, self.settings.google_sheet_assistant_tasks_range
            )
        except GoogleConfigurationError as exc:
            self._audit(
                run_id=payload.run_id,
                action="sheets.write_assistant_tables",
                decision="denied",
                reason=str(exc),
                metadata={},
                carbon_gco2eq=0.0,
            )
            raise

        if not self.settings.google_sheets_write_consent or not payload.consent:
            self._audit(
                run_id=payload.run_id,
                action="sheets.write_assistant_tables",
                decision="denied",
                reason="sheets write consent not granted",
                metadata={"spreadsheet_id": spreadsheet_id},
                carbon_gco2eq=0.0,
            )
            return AssistantTablesOutput(
                run_id=payload.run_id,
                spreadsheet_id=spreadsheet_id,
                consent_required=True,
                warnings=["Consentement requis pour créer des tableaux dans Google Sheets."],
            )

        try:
            service = self._service_instance()
            masked = 0
            used_titles: set[str] = set()
            prepared: list[tuple[str, list[str], list[list[str]]]] = []
            for draft in payload.tables:
                name, count = self._scrub(draft.name, "table name")
                masked += count
                title = self._table_title(name, used_titles)
                columns: list[str] = []
                for column in draft.columns:
                    clean_column, count = self._scrub(column, "table column")
                    masked += count
                    columns.append(clean_column[:64] or "Colonne")
                rows: list[list[str]] = []
                for row in draft.rows:
                    clean_row: list[str] = []
                    for cell in row[: len(columns)]:
                        clean_cell, count = self._scrub(cell, "table cell")
                        masked += count
                        clean_row.append(clean_cell[:200])
                    clean_row.extend([""] * (len(columns) - len(clean_row)))
                    rows.append(clean_row)
                prepared.append((title, columns, rows))

            managed = await self._managed_titles(service, spreadsheet_id, payload.run_id)
            add_requests = [
                {"addSheet": {"properties": {"title": title}}}
                for title, _, _ in prepared
                if title.lower() not in managed
            ]
            if add_requests:
                batch_request = service.spreadsheets().batchUpdate(
                    spreadsheetId=spreadsheet_id, body={"requests": add_requests}
                )
                await self._execute(
                    batch_request, "sheets.write_assistant_tables.add", payload.run_id
                )

            infos: list[AssistantTableInfo] = []
            for title, columns, rows in prepared:
                quoted = self._quoted_title(title)
                clear_request = service.spreadsheets().values().clear(
                    spreadsheetId=spreadsheet_id,
                    range=f"{quoted}!A1:ZZ",
                    body={},
                )
                await self._execute(
                    clear_request, "sheets.write_assistant_tables.clear", payload.run_id
                )
                values = [columns, *rows]
                update_request = service.spreadsheets().values().update(
                    spreadsheetId=spreadsheet_id,
                    range=f"{quoted}!A1",
                    valueInputOption="RAW",
                    body={"values": values},
                )
                await self._execute(
                    update_request, "sheets.write_assistant_tables.write", payload.run_id
                )
                infos.append(
                    AssistantTableInfo(name=title, columns=len(columns), rows=len(rows))
                )

            carbon = self._carbon_delta(carbon_start)
            self._audit(
                run_id=payload.run_id,
                action="sheets.write_assistant_tables",
                decision="executed",
                reason="assistant-designed tables written to managed tabs",
                metadata={
                    "spreadsheet_id": spreadsheet_id,
                    "tables": len(infos),
                    "rows": sum(info.rows for info in infos),
                    "pii_masked": masked,
                },
                carbon_gco2eq=carbon,
            )
            return AssistantTablesOutput(
                run_id=payload.run_id,
                written=True,
                spreadsheet_id=spreadsheet_id,
                tables=infos,
                pii_masked=masked,
                carbon_gco2eq=carbon,
            )
        except (GoogleToolError, PIILeakError) as exc:
            carbon = self._carbon_delta(carbon_start)
            warning = self.scrubber.scrub_text(
                f"Google Sheets indisponible: {type(exc).__name__}: {exc}"
            ).text
            self._audit(
                run_id=payload.run_id,
                action="sheets.write_assistant_tables",
                decision="failed",
                reason=warning,
                metadata={"spreadsheet_id": spreadsheet_id},
                carbon_gco2eq=carbon,
            )
            return AssistantTablesOutput(
                run_id=payload.run_id,
                spreadsheet_id=spreadsheet_id,
                warnings=[warning],
                degraded=True,
                carbon_gco2eq=carbon,
            )

    async def clear_assistant_tables(
        self, payload: AssistantTablesClearInput
    ) -> AssistantTablesClearOutput:
        """Clear data rows in assistant-managed tabs, preserving their headers."""
        carbon_start = len(self.carbon.records)
        try:
            spreadsheet_id, _ = self._target(
                payload.spreadsheet_id, None, self.settings.google_sheet_assistant_tasks_range
            )
        except GoogleConfigurationError as exc:
            self._audit(
                run_id=payload.run_id,
                action="sheets.clear_assistant_tables",
                decision="denied",
                reason=str(exc),
                metadata={},
                carbon_gco2eq=0.0,
            )
            raise

        if not self.settings.google_sheets_write_consent or not payload.consent:
            self._audit(
                run_id=payload.run_id,
                action="sheets.clear_assistant_tables",
                decision="denied",
                reason="sheets write consent not granted",
                metadata={"spreadsheet_id": spreadsheet_id},
                carbon_gco2eq=0.0,
            )
            return AssistantTablesClearOutput(
                run_id=payload.run_id,
                spreadsheet_id=spreadsheet_id,
                consent_required=True,
                warnings=["Consentement requis pour vider les tableaux Google Sheets."],
            )

        try:
            service = self._service_instance()
            managed = await self._managed_titles(service, spreadsheet_id, payload.run_id)
            tables_cleared = 0
            rows_cleared = 0
            for properties in managed.values():
                title = str(properties.get("title") or "")
                data_range = f"{self._quoted_title(title)}!A2:ZZ"
                get_request = service.spreadsheets().values().get(
                    spreadsheetId=spreadsheet_id, range=data_range
                )
                response = await self._execute(
                    get_request, "sheets.clear_assistant_tables.read", payload.run_id
                )
                rows_cleared += len((response or {}).get("values") or [])
                clear_request = service.spreadsheets().values().clear(
                    spreadsheetId=spreadsheet_id, range=data_range, body={}
                )
                await self._execute(
                    clear_request, "sheets.clear_assistant_tables", payload.run_id
                )
                tables_cleared += 1

            carbon = self._carbon_delta(carbon_start)
            self._audit(
                run_id=payload.run_id,
                action="sheets.clear_assistant_tables",
                decision="executed",
                reason="assistant-managed table rows cleared, headers preserved",
                metadata={
                    "spreadsheet_id": spreadsheet_id,
                    "tables_cleared": tables_cleared,
                    "rows_cleared": rows_cleared,
                },
                carbon_gco2eq=carbon,
            )
            return AssistantTablesClearOutput(
                run_id=payload.run_id,
                cleared=True,
                spreadsheet_id=spreadsheet_id,
                tables_cleared=tables_cleared,
                rows_cleared=rows_cleared,
                carbon_gco2eq=carbon,
            )
        except (GoogleToolError, PIILeakError) as exc:
            carbon = self._carbon_delta(carbon_start)
            warning = self.scrubber.scrub_text(
                f"Google Sheets indisponible: {type(exc).__name__}: {exc}"
            ).text
            self._audit(
                run_id=payload.run_id,
                action="sheets.clear_assistant_tables",
                decision="failed",
                reason=warning,
                metadata={"spreadsheet_id": spreadsheet_id},
                carbon_gco2eq=carbon,
            )
            return AssistantTablesClearOutput(
                run_id=payload.run_id,
                spreadsheet_id=spreadsheet_id,
                warnings=[warning],
                degraded=True,
                carbon_gco2eq=carbon,
            )


_current_tools: ContextVar[SheetsTools | None] = ContextVar("swl_sheets_tools", default=None)


def configure_sheets_tools(tools: SheetsTools | None) -> None:
    _current_tools.set(tools)


def current_sheets_tools() -> SheetsTools:
    tools = _current_tools.get()
    return tools or SheetsTools()


def _validate(model: type[Any], payload: Any) -> Any:
    if isinstance(payload, model):
        return payload
    if isinstance(payload, str):
        import json

        payload = json.loads(payload)
    return model.model_validate(payload)


@tool("sheets.log_cognitive_load", args_schema=CognitiveLoadLogInput)
async def log_cognitive_load(payload: CognitiveLoadLogInput | dict[str, Any] | str) -> dict[str, Any]:
    """Append timestamp, workload score, action taken and gCO2eq to Google Sheets."""
    result = await current_sheets_tools().log_cognitive_load(_validate(CognitiveLoadLogInput, payload))
    return result.model_dump(mode="json")


@tool("sheets.append_wellbeing_metrics", args_schema=WellbeingMetricsInput)
async def append_wellbeing_metrics(payload: WellbeingMetricsInput | dict[str, Any] | str) -> dict[str, Any]:
    """Append wellbeing signals and their carbon cost to Google Sheets."""
    result = await current_sheets_tools().append_wellbeing_metrics(
        _validate(WellbeingMetricsInput, payload)
    )
    return result.model_dump(mode="json")


@tool("sheets.write_assistant_tables", args_schema=AssistantTablesInput)
async def write_assistant_tables(
    payload: AssistantTablesInput | dict[str, Any] | str
) -> dict[str, Any]:
    """Create or replace assistant-designed tables in the configured spreadsheet."""
    result = await current_sheets_tools().write_assistant_tables(
        _validate(AssistantTablesInput, payload)
    )
    return result.model_dump(mode="json")


__all__ = [
    "ASSISTANT_TABLE_PREFIX",
    "ASSISTANT_TASK_HEADERS",
    "COGNITIVE_HEADERS",
    "WELLBEING_HEADERS",
    "AssistantTableInfo",
    "AssistantTablesClearInput",
    "AssistantTablesClearOutput",
    "AssistantTablesInput",
    "AssistantTablesOutput",
    "AssistantTaskRow",
    "AssistantTasksClearInput",
    "AssistantTasksClearOutput",
    "AssistantTasksInput",
    "AssistantTasksOutput",
    "CognitiveLoadLogInput",
    "SheetsAppendOutput",
    "SheetsTools",
    "WellbeingMetricsInput",
    "append_wellbeing_metrics",
    "configure_sheets_tools",
    "current_sheets_tools",
    "log_cognitive_load",
    "write_assistant_tables",
]
