"""Application service for the one-input organisation assistant.

The LLM only proposes a typed plan. This module is the only place allowed to turn that
plan into persisted state: it resolves time hints against a single reference clock,
allocates non-overlapping agenda slots, attaches alarms and re-verifies that nothing
raw (or PII) reaches the store, the response, lineage or the carbon ledger.
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from datetime import datetime, timedelta
from typing import Any

from api.schemas import (
    AssistantActionResponse,
    AssistantDueResponse,
    AssistantGoogleSyncResult,
    AssistantOrganizeRequest,
    AssistantOrganizeResponse,
    AssistantStateResponse,
    AssistantTableSummary,
    AssistantTaskStatusRequest,
)
from src.assistant.models import AssistantPlan, AssistantState, CalendarEntry, Reminder, TableDraft, TaskItem
from src.assistant.planner import parse_when
from src.assistant.store import new_id
from src.governance.pii_scrubber import assert_no_pii
from src.tools.calendar_tools import (
    AssistantEventDraft,
    AssistantEventsClearInput,
    AssistantEventsInput,
)
from src.tools.google_common import GoogleConfigurationError
from src.tools.sheets_tools import (
    AssistantTaskRow,
    AssistantTablesClearInput,
    AssistantTablesInput,
    AssistantTasksClearInput,
    AssistantTasksInput,
)

_TOKEN_RE = re.compile(r"\[PII_[A-Z_]+_[0-9a-f]{10}\]")


def _assert_safe(*payloads: Any) -> None:
    """Fail closed on residual PII after one-way tokens have been masked."""
    for payload in payloads:
        serialized = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str)
        assert_no_pii(_TOKEN_RE.sub(" ", serialized))


def _safe_warning(ctx: Any, warning: str) -> str:
    """Re-scrub third-party error text before it can reach the UI or logs."""
    return ctx.scrubber.scrub_text(warning).text


def _apply_plan(store: Any, plan: AssistantPlan, reference_time: datetime | None) -> tuple[AssistantState, dict[str, int], list[str]]:
    base = reference_time.replace(tzinfo=None) if reference_time and reference_time.tzinfo else (reference_time or datetime.now())
    warnings: list[str] = []
    tasks: list[TaskItem] = []
    task_ids: list[str] = []
    created_at = datetime.now()

    for draft in plan.tasks:
        due, _ = parse_when(draft.due_text, base)
        item = TaskItem(
            id=new_id("task"),
            title=draft.title,
            duration_minutes=draft.duration_minutes,
            due_at=due,
            priority=draft.priority,
            status="todo",
            notes=draft.notes,
            source="assistant",
            created_at=created_at,
        )
        tasks.append(item)
        task_ids.append(item.id)

    calendar: list[CalendarEntry] = []
    cursor = base
    for draft in plan.calendar:
        if draft.task_index >= len(task_ids):
            warnings.append(f"créneau ignoré : tâche {draft.task_index} introuvable")
            continue
        task = tasks[draft.task_index]
        start, _ = parse_when(draft.start_text, base)
        if start is None:
            start = cursor
        if start < base:
            start = base
        if start < cursor:
            start = cursor
        duration = draft.duration_minutes or task.duration_minutes
        end = start + timedelta(minutes=duration)
        cursor = end
        calendar.append(
            CalendarEntry(
                id=new_id("cal"),
                task_id=task.id,
                title=task.title,
                start=start,
                end=end,
                category=draft.category,
                source="assistant",
            )
        )

    reminders: list[Reminder] = []
    for draft in plan.reminders:
        if draft.task_index >= len(task_ids):
            warnings.append(f"alarme ignorée : tâche {draft.task_index} introuvable")
            continue
        task = tasks[draft.task_index]
        anchor = next((entry.start for entry in calendar if entry.task_id == task.id), None)
        if anchor is None:
            anchor = task.due_at or base + timedelta(minutes=5 * draft.task_index)
        trigger = anchor - timedelta(minutes=draft.minutes_before)
        reminders.append(
            Reminder(
                id=new_id("rem"),
                task_id=task.id,
                trigger_at=trigger,
                label=draft.label or f"Rappel : {task.title}",
                channel="browser",
                fired=False,
                created_at=created_at,
            )
        )

    state = store.commit(tasks=tasks, calendar=calendar, reminders=reminders)
    counts = {
        "tasks_created": len(tasks),
        "calendar_created": len(calendar),
        "reminders_created": len(reminders),
    }
    return state, counts, warnings


async def _sync_google(
    ctx: Any, state: AssistantState, run_id: str, tables: list[TableDraft]
) -> AssistantGoogleSyncResult:
    """Write the scrubbed plan to Google when the operator opted in.

    Two gates apply: the deployment flag ``SWL_UI_GOOGLE_SYNC`` and the explicit
    "Organiser" submission for this request. Missing credentials, consent or identifiers
    never break the assistant: they degrade to warnings on the response.
    """
    result = AssistantGoogleSyncResult(enabled=bool(ctx.settings.ui_google_sync))
    if not result.enabled:
        return result

    tracker = ctx.services.carbon_tracker
    carbon_start = len(tracker.records)
    entity = ctx.settings.confirmation_token("assistant-ui")[:16]
    consent = True  # the Organiser click is the per-request consent for this write batch

    task_rows = [
        AssistantTaskRow(
            title=task.title,
            due_at=task.due_at,
            duration_minutes=task.duration_minutes,
            status=task.status,
        )
        for task in state.tasks
    ]
    events: list[AssistantEventDraft] = []
    for entry in state.calendar:
        minutes_before: list[int] = []
        for reminder in state.reminders:
            if reminder.task_id != entry.task_id:
                continue
            minutes = (entry.start - reminder.trigger_at).total_seconds() / 60
            if minutes >= 0:
                minutes_before.append(min(1440, int(round(minutes))))
        events.append(
            AssistantEventDraft(
                local_id=entry.id,
                title=entry.title,
                start=entry.start,
                end=entry.end,
                description=f"Tâche {entry.task_id} · source assistant",
                category=entry.category,
                reminder_minutes=minutes_before,
            )
        )
    table_cells = [cell for table in tables for row in table.rows for cell in row]
    _assert_safe(
        entity,
        [row.title for row in task_rows],
        [event.title for event in events],
        [table.name for table in tables],
        [column for table in tables for column in table.columns],
        table_cells,
    )

    if task_rows:
        try:
            sheet = await ctx.google_workflow_ctx.sheets.append_assistant_tasks(
                AssistantTasksInput(
                    run_id=run_id,
                    entity_id=entity,
                    tasks=task_rows,
                    gco2eq=0.0,
                    consent=consent,
                )
            )
            result.sheet_appended = sheet.appended
            result.sheet_rows = len(sheet.rows)
            result.warnings.extend(_safe_warning(ctx, warning) for warning in sheet.warnings)
        except GoogleConfigurationError as exc:
            result.warnings.append(_safe_warning(ctx, f"Google Sheets non configuré: {exc}"))
        except Exception as exc:  # pragma: no cover - defensive third-party isolation
            result.warnings.append(_safe_warning(ctx, f"Google Sheets: {type(exc).__name__}: {exc}"))

    if tables:
        try:
            written = await ctx.google_workflow_ctx.sheets.write_assistant_tables(
                AssistantTablesInput(run_id=run_id, tables=tables, consent=consent)
            )
            result.tables_written = len(written.tables)
            result.tables = [
                AssistantTableSummary.model_validate(info.model_dump()) for info in written.tables
            ]
            result.warnings.extend(_safe_warning(ctx, warning) for warning in written.warnings)
        except GoogleConfigurationError as exc:
            result.warnings.append(_safe_warning(ctx, f"Google Sheets non configuré: {exc}"))
        except Exception as exc:  # pragma: no cover - defensive third-party isolation
            result.warnings.append(_safe_warning(ctx, f"Google Sheets: {type(exc).__name__}: {exc}"))

    if events:
        try:
            agenda = await ctx.google_workflow_ctx.calendar.create_assistant_events(
                AssistantEventsInput(run_id=run_id, events=events, consent=consent)
            )
            result.calendar_created = agenda.created
            result.event_ids = [
                ctx.scrubber.scrub_text(event_id).text for event_id in agenda.event_ids
            ]
            result.warnings.extend(_safe_warning(ctx, warning) for warning in agenda.warnings)
        except GoogleConfigurationError as exc:
            result.warnings.append(_safe_warning(ctx, f"Google Agenda non configuré: {exc}"))
        except Exception as exc:  # pragma: no cover - defensive third-party isolation
            result.warnings.append(_safe_warning(ctx, f"Google Agenda: {type(exc).__name__}: {exc}"))

    result.carbon_gco2eq = round(
        sum(record.emissions_gco2eq for record in tracker.records[carbon_start:]), 6
    )
    if any(
        marker in warning
        for warning in result.warnings
        for marker in ("indisponible", "non configuré", "GoogleConfigurationError", "SWL_GOOGLE_")
    ):
        result.configured = False
    _assert_safe(result.model_dump(mode="json"))
    return result


async def _clear_google(ctx: Any, run_id: str) -> AssistantGoogleSyncResult:
    """Clear only assistant-managed rows/events when the Organiser click consents."""
    result = AssistantGoogleSyncResult(enabled=bool(ctx.settings.ui_google_sync))
    if not result.enabled:
        return result

    tracker = ctx.services.carbon_tracker
    carbon_start = len(tracker.records)
    consent = True  # the Organiser click is the per-request consent for this cleanup

    try:
        sheet = await ctx.google_workflow_ctx.sheets.clear_assistant_tasks(
            AssistantTasksClearInput(run_id=run_id, consent=consent)
        )
        result.sheet_cleared = sheet.cleared
        result.sheet_rows_cleared = sheet.rows_cleared
        result.warnings.extend(_safe_warning(ctx, warning) for warning in sheet.warnings)
    except GoogleConfigurationError as exc:
        result.warnings.append(_safe_warning(ctx, f"Google Sheets non configuré: {exc}"))
    except Exception as exc:  # pragma: no cover - defensive third-party isolation
        result.warnings.append(_safe_warning(ctx, f"Google Sheets: {type(exc).__name__}: {exc}"))

    try:
        tables = await ctx.google_workflow_ctx.sheets.clear_assistant_tables(
            AssistantTablesClearInput(run_id=run_id, consent=consent)
        )
        result.tables_cleared = tables.tables_cleared
        result.warnings.extend(_safe_warning(ctx, warning) for warning in tables.warnings)
    except GoogleConfigurationError as exc:
        result.warnings.append(_safe_warning(ctx, f"Google Sheets non configuré: {exc}"))
    except Exception as exc:  # pragma: no cover - defensive third-party isolation
        result.warnings.append(_safe_warning(ctx, f"Google Sheets: {type(exc).__name__}: {exc}"))

    try:
        agenda = await ctx.google_workflow_ctx.calendar.clear_assistant_events(
            AssistantEventsClearInput(run_id=run_id, consent=consent)
        )
        result.calendar_deleted = agenda.deleted
        result.event_ids = [ctx.scrubber.scrub_text(event_id).text for event_id in agenda.event_ids]
        result.warnings.extend(_safe_warning(ctx, warning) for warning in agenda.warnings)
    except GoogleConfigurationError as exc:
        result.warnings.append(_safe_warning(ctx, f"Google Agenda non configuré: {exc}"))
    except Exception as exc:  # pragma: no cover - defensive third-party isolation
        result.warnings.append(_safe_warning(ctx, f"Google Agenda: {type(exc).__name__}: {exc}"))

    result.carbon_gco2eq = round(
        sum(record.emissions_gco2eq for record in tracker.records[carbon_start:]), 6
    )
    if any(
        marker in warning
        for warning in result.warnings
        for marker in ("indisponible", "non configuré", "GoogleConfigurationError", "SWL_GOOGLE_")
    ):
        result.configured = False
    _assert_safe(result.model_dump(mode="json"))
    return result


async def organize(ctx: Any, payload: AssistantOrganizeRequest) -> AssistantOrganizeResponse:
    run_id = f"assistant-{uuid.uuid4()}"
    tracker = ctx.services.carbon_tracker
    warnings: list[str] = []

    with tracker.track("assistant_organize", "api", run_id):
        result = await asyncio.to_thread(
            ctx.assistant_planner.organize,
            payload.message,
            payload.reference_time,
            payload.language,
        )
        warnings.extend(result.warnings)

        if result.plan.action == "clear":
            state = ctx.assistant_store.clear()
            counts = {
                "tasks_created": 0,
                "calendar_created": 0,
                "reminders_created": 0,
                "tables_created": 0,
            }
            answer = (
                "J’ai vidé la feuille Google, supprimé les tâches et les créneaux de l’assistant."
                if payload.language == "fr"
                else "Cleared the Google sheet and removed the assistant tasks and agenda slots."
            )
            _assert_safe(answer, state.model_dump(mode="json"))
        else:
            state, counts, apply_warnings = _apply_plan(
                ctx.assistant_store, result.plan, payload.reference_time
            )
            warnings.extend(apply_warnings)
            answer = result.plan.message
            _assert_safe(answer, result.plan.model_dump(mode="json"), state.model_dump(mode="json"))

    is_clear = result.plan.action == "clear"
    google = (
        await _clear_google(ctx, run_id)
        if is_clear
        else await _sync_google(ctx, state, run_id, result.plan.tables)
    )
    if not google.configured:
        warnings.extend(google.warnings)
    counts["tables_created"] = google.tables_written

    outputs = (
        ["sheet://tasks/cleared", "agenda://entries/deleted", "alarms://reminders/cleared"]
        if is_clear
        else ["sheet://tasks", "agenda://entries", "alarms://reminders"]
    )
    if google.tables_written or google.tables_cleared:
        outputs.append("sheet://assistant-tables")

    lineage_event = ctx.lineage.record(
        transformer="assistant.clear" if is_clear else "assistant.organize",
        version="0.1.0",
        source="assistant-ui",
        inputs=["scrubbed://user_message"],
        outputs=outputs,
        run_id=run_id,
        metadata={
            "mode": result.mode,
            "pii_masked": result.pii_masked,
            "google_enabled": google.enabled,
            "google_sheet_rows": google.sheet_rows,
            "google_sheet_rows_cleared": google.sheet_rows_cleared,
            "google_tables": google.tables_written,
            "google_tables_cleared": google.tables_cleared,
            "google_calendar_events": google.calendar_created,
            "google_calendar_events_deleted": google.calendar_deleted,
            **counts,
        },
    )
    return AssistantOrganizeResponse(
        run_id=run_id,
        answer=answer,
        mode=result.mode,
        pii_masked=result.pii_masked,
        warnings=warnings,
        state=state,
        carbon=tracker.totals(run_id) | {"backend": tracker.backend},
        lineage_event_id=lineage_event["run"]["runId"],
        google=google,
        **counts,
    )


def get_state(ctx: Any) -> AssistantStateResponse:
    return AssistantStateResponse(
        state=ctx.assistant_store.snapshot(),
        llm_mode=ctx.settings.llm_mode,
    )


def get_due_reminders(ctx: Any, window_minutes: int = 60) -> AssistantDueResponse:
    return AssistantDueResponse(reminders=ctx.assistant_store.due_reminders(window_minutes=window_minutes))


def set_task_status(
    ctx: Any, task_id: str, payload: AssistantTaskStatusRequest
) -> AssistantActionResponse:
    if ctx.assistant_store.set_task_status(task_id, payload.status) is None:
        from api.errors import PipelineValidationError

        raise PipelineValidationError(f"unknown task_id: {task_id}")
    return AssistantActionResponse(ok=True, state=ctx.assistant_store.snapshot())


def acknowledge_reminder(ctx: Any, reminder_id: str) -> AssistantActionResponse:
    if ctx.assistant_store.acknowledge_reminder(reminder_id) is None:
        from api.errors import PipelineValidationError

        raise PipelineValidationError(f"unknown reminder_id: {reminder_id}")
    return AssistantActionResponse(ok=True, state=ctx.assistant_store.snapshot())
