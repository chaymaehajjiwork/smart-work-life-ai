"""Strict API contracts. Unknown fields are rejected rather than silently ignored."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import Field, model_validator

from src.agent.state import (
    AgentWorkflowState,
    TelemetrySummary,
    ToolName,
    WorkflowRequest,
    WorkflowStatus,
)
from src.assistant.models import AssistantState, Reminder
from src.domain import (
    BehavioralEvent,
    CarbonRecord,
    Constraints,
    LoadAssessment,
    QualityReport,
    Recommendation,
    ScheduleEvent,
    StrictModel,
)


class CarbonSummary(StrictModel):
    records: float
    duration_s: float
    energy_kwh: float
    emissions_gco2eq: float
    backend: str


class IngestRequest(StrictModel):
    entity_id: str = Field(min_length=1, max_length=128)
    events: list[ScheduleEvent] = Field(default_factory=list, max_length=500)
    behaviors: list[BehavioralEvent] = Field(default_factory=list, max_length=2000)
    source: str = "calendar"

    @model_validator(mode="after")
    def _non_empty(self) -> IngestRequest:
        if not self.events and not self.behaviors:
            raise ValueError("at least one event or behavior is required")
        return self


class IngestResponse(StrictModel):
    run_id: str
    entity_id: str
    accepted_events: int
    accepted_behaviors: int
    chunks_indexed: int
    quality: QualityReport
    carbon: CarbonSummary
    lineage_event_id: str


class OptimizationRequest(StrictModel):
    entity_id: str = Field(min_length=1, max_length=128)
    events: list[ScheduleEvent] = Field(default_factory=list, max_length=500)
    behaviors: list[BehavioralEvent] = Field(default_factory=list, max_length=2000)
    reference_time: datetime | None = None
    constraints: Constraints | None = None
    language: Literal["en", "fr"] = "en"

    @model_validator(mode="after")
    def _default_reference(self) -> OptimizationRequest:
        if self.reference_time is None:
            self.reference_time = (
                max((event.start for event in self.events), default=None)
                or max((item.ts for item in self.behaviors), default=None)
                or datetime.now(timezone.utc)
            )
        return self


class OptimizationResponse(StrictModel):
    run_id: str
    recommendation: Recommendation
    quality: QualityReport
    retrieval_hits: int
    carbon: CarbonSummary
    lineage_event_id: str


class HealthResponse(StrictModel):
    status: Literal["ok", "degraded"]
    version: str
    environment: str
    vector_backend: str
    carbon_backend: str
    pii_ner_backend: str
    rate_limit_capacity: int
    llm_mode: str
    google_calendar_configured: bool = False
    google_sheets_configured: bool = False
    google_sheet_url: str | None = None
    google_write_consent: bool = False
    ui_google_sync: bool = False


class GoogleConfigUpdateRequest(StrictModel):
    """Values entered in the UI; secrets are written to disk, never echoed back."""

    sheet_id: str = ""
    calendar_id: str = "primary"
    client_secret_json: str | None = None
    enable_sync: bool = False
    calendar_write_consent: bool = False
    sheets_write_consent: bool = False


class GoogleConfigResponse(StrictModel):
    sheet_id: str
    calendar_id: str
    sheet_url: str | None = None
    client_secret_present: bool
    token_present: bool
    ui_google_sync: bool
    write_consent: bool
    calendar_write_consent: bool
    sheets_write_consent: bool
    oauth_in_progress: bool
    oauth_error: str | None = None
    setup_complete: bool


class GoogleConnectResponse(StrictModel):
    started: bool
    status: Literal["starting", "already_connected", "already_running"]
    message: str


class ErrorDetail(StrictModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(StrictModel):
    error: ErrorDetail


class AssistantOrganizeRequest(StrictModel):
    """A single natural-language instruction; no forms, no tool selection."""

    message: str = Field(min_length=1, max_length=2000)
    reference_time: datetime | None = None
    language: Literal["en", "fr"] = "fr"


class AssistantTableSummary(StrictModel):
    """Safe metadata for a table actually written to Google Sheets."""

    name: str = Field(max_length=100)
    columns: int = Field(ge=1, le=12)
    rows: int = Field(ge=0, le=30)


class AssistantGoogleSyncResult(StrictModel):
    """Outcome of the optional UI → Google write-through (never contains raw text)."""

    enabled: bool = False
    configured: bool = True
    sheet_appended: bool = False
    sheet_rows: int = 0
    sheet_cleared: bool = False
    sheet_rows_cleared: int = 0
    tables_written: int = 0
    tables_cleared: int = 0
    tables: list[AssistantTableSummary] = Field(default_factory=list)
    calendar_created: int = 0
    calendar_deleted: int = 0
    event_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    carbon_gco2eq: float = Field(default=0.0, ge=0)


class AssistantOrganizeResponse(StrictModel):
    run_id: str
    answer: str
    mode: Literal["ollama", "rules"]
    pii_masked: int
    tasks_created: int
    calendar_created: int
    reminders_created: int
    tables_created: int = 0
    warnings: list[str] = Field(default_factory=list)
    state: AssistantState
    carbon: CarbonSummary
    lineage_event_id: str | None = None
    google: AssistantGoogleSyncResult = Field(default_factory=lambda: AssistantGoogleSyncResult())


class AssistantStateResponse(StrictModel):
    state: AssistantState
    llm_mode: str


class AssistantTaskStatusRequest(StrictModel):
    status: Literal["todo", "doing", "done"]


class AssistantActionResponse(StrictModel):
    ok: bool
    state: AssistantState


class AssistantDueResponse(StrictModel):
    reminders: list[Reminder]


class LineageResponse(StrictModel):
    run_id: str
    event: dict


class CarbonResponse(StrictModel):
    backend: str
    grid_intensity_g_per_kwh: float
    totals: dict
    records: list[CarbonRecord]


class AgentContextData(StrictModel):
    """Optional working memory supplied by the console for tool calls."""

    entity_id: str = "anonymous"
    events: list[ScheduleEvent] = Field(default_factory=list, max_length=500)
    behaviors: list[BehavioralEvent] = Field(default_factory=list, max_length=2000)
    reference_time: datetime | None = None
    constraints: Constraints | None = None
    text: str | None = Field(default=None, max_length=4000)
    run_id: str | None = None


class AgentInvokeRequest(StrictModel):
    message: str = Field(min_length=1, max_length=2000)
    language: Literal["en", "fr"] = "fr"
    context: AgentContextData | None = None


class AgentToolCall(StrictModel):
    tool: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    duration_ms: float
    success: bool
    error: str | None = None


class AgentInvokeResponse(StrictModel):
    run_id: str
    message: str
    language: str
    plan: list[str]
    answer: str
    tool_calls: list[AgentToolCall]
    carbon: CarbonSummary
    lineage_event_id: str | None = None


# -- Governed Google Calendar / Sheets workflow -------------------------------

GoogleWorkflowRequest = WorkflowRequest
GoogleWorkflowStateResponse = AgentWorkflowState


class GoogleToolCallSummary(StrictModel):
    name: ToolName
    success: bool
    degraded: bool
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    carbon_gco2eq: float = 0.0


class GoogleWorkflowResponse(StrictModel):
    run_id: str
    status: WorkflowStatus
    phase: str
    answer: str
    pii_masked: int
    workload_score: float | None = None
    bindings: list[str] = Field(default_factory=list)
    tool_calls: list[GoogleToolCallSummary] = Field(default_factory=list)
    confirmation_challenges: dict[str, str] = Field(default_factory=dict)
    telemetry: TelemetrySummary
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
