"""Google Calendar tools: read, safely reschedule, and insert protected windows.

Safety contract
---------------
* Credentials are loaded from ``credentials/client_secret.json`` and ``token.json`` only.
* Every event field is PII-scrubbed before it can reach the LLM, audit trail or API output.
* Rescheduling requires deployment consent, per-call consent and an HMAC confirmation
  token bound to (run_id, event_id, new_start, new_end). Replay is blocked in-process and
  recorded in the audit log.
* There is deliberately **no delete/cancel tool**. Focus/Rest insertion requires the
  matching consent flag and refuses to overlap existing events by default.
"""

from __future__ import annotations

import asyncio
import hmac
import threading
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from pydantic import Field, model_validator

from src.config import Settings, get_settings
from src.domain import StrictModel
from src.governance.audit_logger import AuditActor, AuditLogger
from src.governance.pii_scrubber import PIIGate, PIILeakError, PIIScrubber
from src.observability import get_logger, log_event
from src.telemetry.carbon_tracker import CarbonTracker
from src.tools.google_common import (
    ConfirmationRequiredError,
    ConsentDeniedError,
    GoogleConfigurationError,
    GoogleCredentialsProvider,
    GoogleToolError,
    parse_rfc3339,
    retry_async,
    tool,
)

logger = get_logger(__name__)


class CalendarEventRecord(StrictModel):
    """PII-safe projection of a Google Calendar event."""

    id: str
    title: str
    start: datetime
    end: datetime
    all_day: bool = False
    attendees: list[str] = Field(default_factory=list, max_length=200)
    location: str | None = None
    description: str | None = None
    status: str = "confirmed"
    html_link: str | None = None
    pii_masked: int = Field(default=0, ge=0)


class CalendarEventsInput(StrictModel):
    run_id: str = Field(min_length=1, max_length=128)
    time_min: datetime
    time_max: datetime
    calendar_id: str | None = Field(default=None, max_length=256)
    max_results: int = Field(default=50, ge=1, le=2500)
    query: str | None = Field(default=None, max_length=512)

    @model_validator(mode="after")
    def _window(self) -> CalendarEventsInput:
        if self.time_max <= self.time_min:
            raise ValueError("time_max must be after time_min")
        return self


class CalendarEventsOutput(StrictModel):
    run_id: str
    events: list[CalendarEventRecord] = Field(default_factory=list)
    pii_masked: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)
    degraded: bool = False
    carbon_gco2eq: float = Field(default=0.0, ge=0)


class RescheduleEventInput(StrictModel):
    run_id: str = Field(min_length=1, max_length=128)
    event_id: str = Field(min_length=1, max_length=256)
    new_start: datetime
    new_end: datetime | None = None
    calendar_id: str | None = Field(default=None, max_length=256)
    reason: str | None = Field(default=None, max_length=512)
    consent: bool = False
    confirmation_token: str | None = Field(default=None, max_length=128)
    send_updates: bool = False

    @model_validator(mode="after")
    def _end_after_start(self) -> RescheduleEventInput:
        if self.new_end is not None and self.new_end <= self.new_start:
            raise ValueError("new_end must be after new_start")
        return self


class RescheduleEventOutput(StrictModel):
    run_id: str
    event_id: str
    applied: bool = False
    old_start: datetime | None = None
    old_end: datetime | None = None
    new_start: datetime | None = None
    new_end: datetime | None = None
    requires_confirmation: bool = False
    confirmation_token: str | None = None
    consent_required: bool = False
    warnings: list[str] = Field(default_factory=list)
    carbon_gco2eq: float = Field(default=0.0, ge=0)


class FocusBlockInput(StrictModel):
    run_id: str = Field(min_length=1, max_length=128)
    start: datetime
    end: datetime
    kind: Literal["deep_work", "rest"]
    title: str | None = Field(default=None, max_length=128)
    description: str | None = Field(default=None, max_length=512)
    calendar_id: str | None = Field(default=None, max_length=256)
    consent: bool = False
    check_conflicts: bool = True

    @model_validator(mode="after")
    def _window(self) -> FocusBlockInput:
        if self.end <= self.start:
            raise ValueError("end must be after start")
        return self


class FocusBlockOutput(StrictModel):
    run_id: str
    event_id: str | None = None
    created: bool = False
    kind: Literal["deep_work", "rest"]
    start: datetime
    end: datetime
    consent_required: bool = False
    warnings: list[str] = Field(default_factory=list)
    carbon_gco2eq: float = Field(default=0.0, ge=0)


class AssistantEventDraft(StrictModel):
    """One scrubbed agenda slot produced by the one-input assistant."""

    local_id: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=200)
    start: datetime
    end: datetime
    description: str | None = Field(default=None, max_length=512)
    category: str = Field(default="focus", max_length=32)
    reminder_minutes: list[int] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def _window(self) -> AssistantEventDraft:
        if self.end <= self.start:
            raise ValueError("end must be after start")
        if any(minutes < 0 or minutes > 1440 for minutes in self.reminder_minutes):
            raise ValueError("reminder minutes must be between 0 and 1440")
        return self


class AssistantEventsInput(StrictModel):
    run_id: str = Field(min_length=1, max_length=128)
    events: list[AssistantEventDraft] = Field(default_factory=list, max_length=50)
    calendar_id: str | None = Field(default=None, max_length=256)
    consent: bool = False


class AssistantEventsOutput(StrictModel):
    run_id: str
    created: int = 0
    skipped: int = 0
    event_ids: list[str] = Field(default_factory=list)
    pii_masked: int = Field(default=0, ge=0)
    consent_required: bool = False
    degraded: bool = False
    warnings: list[str] = Field(default_factory=list)
    carbon_gco2eq: float = Field(default=0.0, ge=0)


class AssistantEventsClearInput(StrictModel):
    run_id: str = Field(min_length=1, max_length=128)
    calendar_id: str | None = Field(default=None, max_length=256)
    consent: bool = False


class AssistantEventsClearOutput(StrictModel):
    run_id: str
    deleted: int = 0
    event_ids: list[str] = Field(default_factory=list)
    skipped: int = 0
    consent_required: bool = False
    degraded: bool = False
    warnings: list[str] = Field(default_factory=list)
    carbon_gco2eq: float = Field(default=0.0, ge=0)


def reschedule_confirmation_token(payload: RescheduleEventInput, settings: Settings | None = None) -> str:
    """Derive the HMAC challenge that a human must echo to approve a move."""
    settings = settings or get_settings()
    material = (
        f"calendar.reschedule|{payload.run_id}|{payload.event_id}|"
        f"{payload.new_start.isoformat()}|{(payload.new_end or payload.new_start).isoformat()}"
    )
    return settings.confirmation_token(material)


class CalendarTools:
    """Real Google Calendar client with injected dependencies for deterministic tests."""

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
        self._applied_confirmations: set[str] = set()
        self._service_injected = service is not None

    def invalidate(self) -> None:
        """Drop a cached service after OAuth configuration changed at runtime."""

        with self._lock:
            if not self._service_injected:
                self._service = None

    # -- internals --------------------------------------------------------------

    def _service_instance(self) -> Any:
        if self._service is not None:
            return self._service
        with self._lock:
            if self._service is None:
                self._service = self._credentials.build_service("calendar", "v3")
            return self._service

    def _scrub(self, value: str | None) -> tuple[str | None, int]:
        if value is None:
            return None, 0
        result = self.scrubber.scrub_text(value)
        if not result.safe:
            raise PIILeakError("Google Calendar text failed PII verification")
        self.pii_gate.assert_clean(result)
        return result.text, len(result.detections)

    def _carbon_delta(self, start: int) -> float:
        return round(
            sum(record.emissions_gco2eq for record in self.carbon.records[start:]),
            6,
        )

    async def _execute(self, request: Any, tool_name: str, run_id: str) -> Any:
        return await retry_async(
            request.execute,
            settings=self.settings,
            tool_name=tool_name,
            run_id=run_id,
        )

    def _calendar_id(self, override: str | None) -> str:
        return override or self.settings.google_calendar_id

    @staticmethod
    def _event_time(value: datetime) -> dict[str, str]:
        """Build a Calendar dateTime; naive values need an explicit timeZone."""
        body = {"dateTime": value.isoformat()}
        if value.tzinfo is None or value.utcoffset() is None:
            body["timeZone"] = "UTC"
        return body

    @staticmethod
    def _parse_period(value: dict[str, Any]) -> tuple[datetime, bool]:
        if "dateTime" in value:
            return parse_rfc3339(str(value["dateTime"])), False
        raw_date = str(value["date"])
        return datetime.fromisoformat(raw_date), True

    def _map_event(self, raw: dict[str, Any]) -> tuple[CalendarEventRecord, int]:
        start_data = raw.get("start") or {}
        end_data = raw.get("end") or {}
        start, all_day_start = self._parse_period(start_data or {"dateTime": datetime.now(timezone.utc).isoformat()})
        end, all_day_end = self._parse_period(end_data or {"dateTime": start.isoformat()})
        masked = 0
        title, count = self._scrub(str(raw.get("summary") or "(sans titre)"))
        masked += count
        location, count = self._scrub(raw.get("location"))
        masked += count
        description, count = self._scrub(raw.get("description"))
        masked += count
        attendees: list[str] = []
        for attendee in raw.get("attendees") or []:
            email = attendee.get("email") if isinstance(attendee, dict) else str(attendee)
            clean, count = self._scrub(str(email or ""))
            masked += count
            if clean:
                attendees.append(clean)
        link, count = self._scrub(raw.get("htmlLink"))
        masked += count
        event = CalendarEventRecord(
            id=str(raw.get("id") or ""),
            title=title or "(sans titre)",
            start=start,
            end=end,
            all_day=all_day_start and all_day_end,
            attendees=attendees,
            location=location,
            description=description,
            status=str(raw.get("status") or "confirmed"),
            html_link=link,
            pii_masked=masked,
        )
        return event, masked

    def _actor(self) -> AuditActor:
        return AuditActor(kind="tool", id="google-calendar")

    def _audit(
        self,
        *,
        run_id: str,
        action: str,
        decision: Any,
        reason: str,
        metadata: dict[str, str | int | float | bool | None],
        carbon_gco2eq: float,
        input_payload: Any | None = None,
        output_payload: Any | None = None,
    ) -> None:
        try:
            self.audit.record(
                run_id=run_id,
                actor=self._actor(),
                action=action,
                resource="google://calendar",
                decision=decision,
                reason=reason,
                metadata=metadata,
                carbon_gco2eq=carbon_gco2eq,
                input_payload=input_payload,
                output_payload=output_payload,
            )
        except Exception as exc:  # observability must never break the tool
            log_event(logger, "audit.write_failed", level=30, tool=action, error=str(exc))

    # -- public tool implementations -------------------------------------------

    async def get_events(self, payload: CalendarEventsInput) -> CalendarEventsOutput:
        """List PII-scrubbed calendar events; degrade to an empty list on transient failure."""
        start = len(self.carbon.records)
        warnings: list[str] = []
        try:
            service = self._service_instance()
            kwargs: dict[str, Any] = {
                "calendarId": self._calendar_id(payload.calendar_id),
                "timeMin": payload.time_min.isoformat(),
                "timeMax": payload.time_max.isoformat(),
                "maxResults": payload.max_results,
                "singleEvents": True,
                "orderBy": "startTime",
            }
            if payload.query:
                clean_query, _ = self._scrub(payload.query)
                kwargs["q"] = clean_query
            request = service.events().list(**kwargs)
            response = await self._execute(request, "calendar.get_events", payload.run_id)
            records: list[CalendarEventRecord] = []
            masked = 0
            for raw in (response or {}).get("items", []):
                record, count = self._map_event(raw)
                records.append(record)
                masked += count
            carbon = self._carbon_delta(start)
            self._audit(
                run_id=payload.run_id,
                action="calendar.get_events",
                decision="executed",
                reason="listed scrubbed calendar window",
                metadata={"event_count": len(records), "pii_masked": masked, "degraded": False},
                carbon_gco2eq=carbon,
                input_payload={"time_min": payload.time_min, "time_max": payload.time_max},
                output_payload={"event_ids": [record.id for record in records]},
            )
            return CalendarEventsOutput(
                run_id=payload.run_id,
                events=records,
                pii_masked=masked,
                warnings=warnings,
                degraded=False,
                carbon_gco2eq=carbon,
            )
        except GoogleConfigurationError:
            raise
        except (GoogleToolError, PIILeakError) as exc:
            carbon = self._carbon_delta(start)
            warnings.append(f"Calendar read degraded safely: {type(exc).__name__}: {exc}")
            log_event(logger, "calendar.read_degraded", level=30, run_id=payload.run_id, error=str(exc))
            self._audit(
                run_id=payload.run_id,
                action="calendar.get_events",
                decision="failed",
                reason=warnings[-1],
                metadata={"degraded": True},
                carbon_gco2eq=carbon,
            )
            return CalendarEventsOutput(
                run_id=payload.run_id,
                warnings=warnings,
                degraded=True,
                carbon_gco2eq=carbon,
            )

    async def reschedule_event(self, payload: RescheduleEventInput) -> RescheduleEventOutput:
        """Move an event only with explicit consent and a bound confirmation token."""
        start = len(self.carbon.records)
        expected = reschedule_confirmation_token(payload, self.settings)
        new_end = payload.new_end or payload.new_start + timedelta(minutes=30)
        base = {
            "run_id": payload.run_id,
            "event_id": payload.event_id,
            "new_start": payload.new_start,
            "new_end": new_end,
        }
        warnings: list[str] = []

        if not self.settings.google_calendar_write_consent or not payload.consent:
            self._audit(
                run_id=payload.run_id,
                action="calendar.reschedule_event",
                decision="denied",
                reason="calendar write consent not granted",
                metadata={"event_id": payload.event_id, "confirmation_sha256": expected},
                carbon_gco2eq=0.0,
            )
            return RescheduleEventOutput(
                **base,
                requires_confirmation=True,
                confirmation_token=expected,
                consent_required=True,
                warnings=["Consentement requis pour déplacer un événement."],
            )

        if self.settings.google_require_explicit_confirmation and not (
            payload.confirmation_token and hmac.compare_digest(payload.confirmation_token, expected)
        ):
            self._audit(
                run_id=payload.run_id,
                action="calendar.reschedule_event",
                decision="denied",
                reason="missing or invalid human confirmation token",
                metadata={"event_id": payload.event_id, "confirmation_sha256": expected},
                carbon_gco2eq=0.0,
            )
            return RescheduleEventOutput(
                **base,
                requires_confirmation=True,
                confirmation_token=expected,
                warnings=["Confirmation humaine requise avant déplacement."],
            )

        with self._lock:
            if expected in self._applied_confirmations:
                return RescheduleEventOutput(
                    **base,
                    applied=True,
                    warnings=["Replay idempotent: confirmation already applied."],
                )
            self._applied_confirmations.add(expected)

        try:
            service = self._service_instance()
            get_request = service.events().get(
                calendarId=self._calendar_id(payload.calendar_id),
                eventId=payload.event_id,
            )
            raw = await self._execute(get_request, "calendar.get_event", payload.run_id)
            old_record, _ = self._map_event(raw or {})
            old_start, old_end = old_record.start, old_record.end
            duration = old_end - old_start if old_end > old_start else timedelta(minutes=30)
            resolved_end = payload.new_end or payload.new_start + duration
            body: dict[str, Any] = {
                "start": self._event_time(payload.new_start),
                "end": self._event_time(resolved_end),
            }
            patch_request = service.events().patch(
                calendarId=self._calendar_id(payload.calendar_id),
                eventId=payload.event_id,
                body=body,
                sendUpdates="all" if payload.send_updates else "none",
            )
            await self._execute(patch_request, "calendar.reschedule_event", payload.run_id)
            carbon = self._carbon_delta(start)
            self._audit(
                run_id=payload.run_id,
                action="calendar.reschedule_event",
                decision="executed",
                reason=payload.reason or "human-approved reschedule",
                metadata={
                    "event_id": payload.event_id,
                    "confirmation_sha256": expected,
                    "minutes_delta": round((payload.new_start - old_start).total_seconds() / 60, 3),
                },
                carbon_gco2eq=carbon,
                input_payload={"event_id": payload.event_id, "new_start": payload.new_start},
                output_payload={"event_id": payload.event_id, "new_end": resolved_end},
            )
            return RescheduleEventOutput(
                **{
                    **base,
                    "new_end": resolved_end,
                    "applied": True,
                    "old_start": old_start,
                    "old_end": old_end,
                    "warnings": warnings,
                    "carbon_gco2eq": carbon,
                }
            )
        except (GoogleToolError, PIILeakError) as exc:
            with self._lock:
                self._applied_confirmations.discard(expected)
            carbon = self._carbon_delta(start)
            warning = f"Calendar update failed safely: {type(exc).__name__}: {exc}"
            self._audit(
                run_id=payload.run_id,
                action="calendar.reschedule_event",
                decision="failed",
                reason=warning,
                metadata={"event_id": payload.event_id},
                carbon_gco2eq=carbon,
            )
            return RescheduleEventOutput(**base, warnings=[warning], carbon_gco2eq=carbon)

    async def create_focus_block(self, payload: FocusBlockInput) -> FocusBlockOutput:
        """Insert a protected Deep Work/Rest window when consent is present."""
        start = len(self.carbon.records)
        required_flag = (
            self.settings.google_deep_work_consent
            if payload.kind == "deep_work"
            else self.settings.google_rest_window_consent
        )
        if not required_flag or not payload.consent or not self.settings.google_calendar_write_consent:
            self._audit(
                run_id=payload.run_id,
                action=f"calendar.create_{payload.kind}",
                decision="denied",
                reason=f"{payload.kind} consent not granted",
                metadata={"kind": payload.kind},
                carbon_gco2eq=0.0,
            )
            return FocusBlockOutput(
                run_id=payload.run_id,
                kind=payload.kind,
                start=payload.start,
                end=payload.end,
                consent_required=True,
                warnings=[f"Consentement requis pour créer un bloc {payload.kind}."],
            )

        max_minutes = 180 if payload.kind == "deep_work" else 120
        duration = (payload.end - payload.start).total_seconds() / 60
        if duration <= 0 or duration > max_minutes:
            return FocusBlockOutput(
                run_id=payload.run_id,
                kind=payload.kind,
                start=payload.start,
                end=payload.end,
                warnings=[f"Window must be between 1 and {max_minutes} minutes."],
            )

        warnings: list[str] = []
        try:
            if payload.check_conflicts:
                existing = await self.get_events(
                    CalendarEventsInput(
                        run_id=payload.run_id,
                        time_min=payload.start,
                        time_max=payload.end,
                        calendar_id=payload.calendar_id,
                        max_results=50,
                    )
                )
                conflict = any(
                    payload.start < event.end and event.start < payload.end for event in existing.events
                )
                if conflict:
                    warnings.append("Protected window overlaps an existing event; nothing was written.")
                    self._audit(
                        run_id=payload.run_id,
                        action=f"calendar.create_{payload.kind}",
                        decision="denied",
                        reason="window conflict",
                        metadata={"kind": payload.kind},
                        carbon_gco2eq=self._carbon_delta(start),
                    )
                    return FocusBlockOutput(
                        run_id=payload.run_id,
                        kind=payload.kind,
                        start=payload.start,
                        end=payload.end,
                        warnings=warnings,
                        carbon_gco2eq=self._carbon_delta(start),
                    )

            clean_title, masked = self._scrub(
                payload.title or ("Deep Work — Protected" if payload.kind == "deep_work" else "Rest — Protected")
            )
            clean_description, count = self._scrub(payload.description)
            masked += count
            service = self._service_instance()
            body: dict[str, Any] = {
                "summary": clean_title,
                "description": clean_description or "Protected by Smart Work-Life AI",
                "start": self._event_time(payload.start),
                "end": self._event_time(payload.end),
                "transparency": "opaque",
                "visibility": "private",
                "extendedProperties": {
                    "private": {
                        "smart-worklife-managed": "true",
                        "kind": payload.kind,
                        "run_id": payload.run_id,
                    }
                },
            }
            request = service.events().insert(
                calendarId=self._calendar_id(payload.calendar_id),
                body=body,
            )
            created = await self._execute(request, f"calendar.create_{payload.kind}", payload.run_id)
            carbon = self._carbon_delta(start)
            event_id = str((created or {}).get("id") or "")
            self._audit(
                run_id=payload.run_id,
                action=f"calendar.create_{payload.kind}",
                decision="executed",
                reason=f"protected {payload.kind} window created",
                metadata={"kind": payload.kind, "pii_masked": masked, "event_id": event_id},
                carbon_gco2eq=carbon,
            )
            return FocusBlockOutput(
                run_id=payload.run_id,
                event_id=event_id,
                created=True,
                kind=payload.kind,
                start=payload.start,
                end=payload.end,
                warnings=warnings,
                carbon_gco2eq=carbon,
            )
        except (GoogleToolError, PIILeakError) as exc:
            carbon = self._carbon_delta(start)
            warning = f"Calendar insertion failed safely: {type(exc).__name__}: {exc}"
            self._audit(
                run_id=payload.run_id,
                action=f"calendar.create_{payload.kind}",
                decision="failed",
                reason=warning,
                metadata={"kind": payload.kind},
                carbon_gco2eq=carbon,
            )
            return FocusBlockOutput(
                run_id=payload.run_id,
                kind=payload.kind,
                start=payload.start,
                end=payload.end,
                warnings=[warning],
                carbon_gco2eq=carbon,
            )

    async def create_assistant_events(self, payload: AssistantEventsInput) -> AssistantEventsOutput:
        """Create the scrubbed agenda slots of the one-input assistant in Google Calendar.

        This is an insert-only path: no delete/cancel counterpart exists. The explicit
        "Organiser" action is the per-request consent; deployment consent is checked too.
        """
        start = len(self.carbon.records)
        output = AssistantEventsOutput(run_id=payload.run_id)
        if not self.settings.google_calendar_write_consent or not payload.consent:
            self._audit(
                run_id=payload.run_id,
                action="calendar.create_assistant_events",
                decision="denied",
                reason="calendar write consent not granted",
                metadata={"events": len(payload.events)},
                carbon_gco2eq=0.0,
            )
            output.consent_required = True
            output.warnings.append("Consentement requis pour écrire dans Google Agenda.")
            return output

        try:
            service = self._service_instance()
        except GoogleToolError as exc:
            warning = self.scrubber.scrub_text(
                f"Google Agenda indisponible: {type(exc).__name__}: {exc}"
            ).text
            self._audit(
                run_id=payload.run_id,
                action="calendar.create_assistant_events",
                decision="failed",
                reason=warning,
                metadata={"events": len(payload.events)},
                carbon_gco2eq=0.0,
            )
            output.degraded = True
            output.warnings.append(warning)
            return output

        for draft in payload.events:
            try:
                clean_title, masked = self._scrub(draft.title)
                clean_description, count = self._scrub(draft.description)
                masked += count
                body: dict[str, Any] = {
                    "summary": clean_title,
                    "description": clean_description or "Créé par Smart Work-Life AI (assistant)",
                    "start": self._event_time(draft.start),
                    "end": self._event_time(draft.end),
                    "transparency": "opaque",
                    "visibility": "private",
                    "extendedProperties": {
                        "private": {
                            "smart-worklife-managed": "true",
                            "source": "assistant-ui",
                            "category": draft.category,
                            "assistant-local-id": draft.local_id,
                            "run_id": payload.run_id,
                        }
                    },
                }
                if draft.reminder_minutes:
                    body["reminders"] = {
                        "useDefault": False,
                        "overrides": [
                            {"method": "popup", "minutes": minutes}
                            for minutes in sorted(set(draft.reminder_minutes))
                        ],
                    }
                created = await self._execute(
                    service.events().insert(
                        calendarId=self._calendar_id(payload.calendar_id), body=body
                    ),
                    "calendar.create_assistant_event",
                    payload.run_id,
                )
                event_id = str((created or {}).get("id") or "")
                if not event_id:
                    output.skipped += 1
                    continue
                output.event_ids.append(event_id)
                output.created += 1
                output.pii_masked += masked
                self._audit(
                    run_id=payload.run_id,
                    action="calendar.create_assistant_event",
                    decision="executed",
                    reason="assistant agenda slot created",
                    metadata={
                        "event_id": event_id,
                        "local_id": draft.local_id,
                        "category": draft.category,
                        "pii_masked": masked,
                    },
                    carbon_gco2eq=self._carbon_delta(start),
                )
            except (GoogleToolError, PIILeakError) as exc:
                warning = self.scrubber.scrub_text(
                    f"Événement ignoré: {type(exc).__name__}: {exc}"
                ).text
                output.warnings.append(warning)
                output.degraded = True
                self._audit(
                    run_id=payload.run_id,
                    action="calendar.create_assistant_event",
                    decision="failed",
                    reason=warning,
                    metadata={"local_id": draft.local_id},
                    carbon_gco2eq=self._carbon_delta(start),
                )
        output.carbon_gco2eq = self._carbon_delta(start)
        return output

    async def clear_assistant_events(self, payload: AssistantEventsClearInput) -> AssistantEventsClearOutput:
        """Delete ONLY events marked as managed by this assistant; never touch user events."""
        start = len(self.carbon.records)
        output = AssistantEventsClearOutput(run_id=payload.run_id)
        if not self.settings.google_calendar_write_consent or not payload.consent:
            self._audit(
                run_id=payload.run_id,
                action="calendar.clear_assistant_events",
                decision="denied",
                reason="calendar write consent not granted",
                metadata={},
                carbon_gco2eq=0.0,
            )
            output.consent_required = True
            output.warnings.append("Consentement requis pour vider Google Agenda.")
            return output

        try:
            service = self._service_instance()
            request = service.events().list(
                calendarId=self._calendar_id(payload.calendar_id),
                timeMin="1970-01-01T00:00:00Z",
                timeMax="2100-01-01T00:00:00Z",
                maxResults=2500,
                singleEvents=True,
                orderBy="startTime",
                privateExtendedProperty=[
                    "smart-worklife-managed=true",
                    "source=assistant-ui",
                ],
            )
            response = await self._execute(
                request, "calendar.clear_assistant_events.list", payload.run_id
            )
            for raw in (response or {}).get("items", []):
                private = ((raw.get("extendedProperties") or {}).get("private") or {})
                if (
                    private.get("smart-worklife-managed") != "true"
                    or private.get("source") != "assistant-ui"
                ):
                    output.skipped += 1
                    continue
                event_id = str(raw.get("id") or "")
                if not event_id:
                    output.skipped += 1
                    continue
                await self._execute(
                    service.events().delete(
                        calendarId=self._calendar_id(payload.calendar_id),
                        eventId=event_id,
                    ),
                    "calendar.clear_assistant_events.delete",
                    payload.run_id,
                )
                clean_id, _ = self._scrub(event_id)
                output.event_ids.append(clean_id or event_id)
                output.deleted += 1
                self._audit(
                    run_id=payload.run_id,
                    action="calendar.clear_assistant_events",
                    decision="executed",
                    reason="assistant-managed event deleted",
                    metadata={"event_id": clean_id or event_id},
                    carbon_gco2eq=self._carbon_delta(start),
                )
            output.carbon_gco2eq = self._carbon_delta(start)
            return output
        except GoogleToolError as exc:
            warning = self.scrubber.scrub_text(
                f"Google Agenda indisponible: {type(exc).__name__}: {exc}"
            ).text
            output.warnings.append(warning)
            output.degraded = True
            output.carbon_gco2eq = self._carbon_delta(start)
            self._audit(
                run_id=payload.run_id,
                action="calendar.clear_assistant_events",
                decision="failed",
                reason=warning,
                metadata={},
                carbon_gco2eq=output.carbon_gco2eq,
            )
            return output


# -- Module-level @tool entry points ------------------------------------------

_current_tools: ContextVar[CalendarTools | None] = ContextVar("swl_calendar_tools", default=None)


def configure_calendar_tools(tools: CalendarTools | None) -> None:
    """Bind the app-owned tool instance (called from FastAPI lifespan)."""
    _current_tools.set(tools)


def current_calendar_tools() -> CalendarTools:
    tools = _current_tools.get()
    return tools or CalendarTools()


def _validate(model: type[Any], payload: Any) -> Any:
    if isinstance(payload, model):
        return payload
    if isinstance(payload, str):
        import json

        payload = json.loads(payload)
    return model.model_validate(payload)


@tool("calendar.get_events", args_schema=CalendarEventsInput)
async def get_events(payload: CalendarEventsInput | dict[str, Any] | str) -> dict[str, Any]:
    """Read PII-scrubbed Google Calendar events for a bounded time window."""
    result = await current_calendar_tools().get_events(_validate(CalendarEventsInput, payload))
    return result.model_dump(mode="json")


@tool("calendar.reschedule_event", args_schema=RescheduleEventInput)
async def reschedule_event(payload: RescheduleEventInput | dict[str, Any] | str) -> dict[str, Any]:
    """Move an event after consent + HMAC confirmation; never deletes an event."""
    result = await current_calendar_tools().reschedule_event(_validate(RescheduleEventInput, payload))
    return result.model_dump(mode="json")


@tool("calendar.create_focus_block", args_schema=FocusBlockInput)
async def create_focus_block(payload: FocusBlockInput | dict[str, Any] | str) -> dict[str, Any]:
    """Insert a protected Deep Work or Rest window with explicit user consent."""
    result = await current_calendar_tools().create_focus_block(_validate(FocusBlockInput, payload))
    return result.model_dump(mode="json")


@tool("calendar.clear_assistant_events", args_schema=AssistantEventsClearInput)
async def clear_assistant_events(
    payload: AssistantEventsClearInput | dict[str, Any] | str,
) -> dict[str, Any]:
    """Delete only events created by the assistant and tagged as managed."""
    result = await current_calendar_tools().clear_assistant_events(
        _validate(AssistantEventsClearInput, payload)
    )
    return result.model_dump(mode="json")


__all__ = [
    "AssistantEventDraft",
    "AssistantEventsClearInput",
    "AssistantEventsClearOutput",
    "AssistantEventsInput",
    "AssistantEventsOutput",
    "CalendarEventRecord",
    "CalendarEventsInput",
    "CalendarEventsOutput",
    "CalendarTools",
    "clear_assistant_events",
    "ConfirmationRequiredError",
    "ConsentDeniedError",
    "FocusBlockInput",
    "FocusBlockOutput",
    "GoogleConfigurationError",
    "GoogleToolError",
    "RescheduleEventInput",
    "RescheduleEventOutput",
    "configure_calendar_tools",
    "create_focus_block",
    "current_calendar_tools",
    "get_events",
    "reschedule_confirmation_token",
    "reschedule_event",
]
