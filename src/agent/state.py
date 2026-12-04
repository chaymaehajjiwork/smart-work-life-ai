"""Strict, persistable state contracts for the governed Google agent workflow.

The state object intentionally excludes raw user text: after the input node it holds only
the HMAC tokenised message, its SHA-256 fingerprint, and derived decisions. This makes it
safe to persist to a JSONL checkpointer without leaking PII into disk or telemetry.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import Field, field_validator, model_validator

from src.domain import BehavioralEvent, LoadAssessment, ScheduleEvent, StrictModel
from src.governance.audit_logger import canonical_digest


class WorkflowPhase(str, Enum):
    INPUT = "input"
    PII_SCRUBBING = "pii_scrubbing"
    COGNITIVE_LOAD = "cognitive_load"
    LLM_DECISION = "llm_decision"
    HUMAN_VALIDATION = "human_validation"
    TOOL_EXECUTION = "tool_execution"
    TELEMETRY = "telemetry_logging"
    DONE = "end"
    FAILED = "failed"


class WorkflowStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    COMPLETED = "completed"
    DEGRADED = "degraded"
    FAILED = "failed"


class ToolName(str, Enum):
    CALENDAR_GET_EVENTS = "calendar.get_events"
    CALENDAR_RESCHEDULE = "calendar.reschedule_event"
    CALENDAR_CREATE_FOCUS_BLOCK = "calendar.create_focus_block"
    SHEETS_LOG_COGNITIVE_LOAD = "sheets.log_cognitive_load"
    SHEETS_APPEND_WELLBEING = "sheets.append_wellbeing_metrics"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class WorkflowConsent(StrictModel):
    """Request-level consent; deployment flags are checked as a second gate."""

    calendar_read: bool = False
    calendar_write: bool = False
    sheets_write: bool = False
    deep_work: bool = False
    rest_window: bool = False


class WorkflowRequest(StrictModel):
    """Inbound agent request. ``message`` is transient and never persisted."""

    run_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=2000)
    reference_time: datetime
    entity_id: str = Field(min_length=1, max_length=128)
    language: str = Field(default="fr", pattern="^(en|fr)$")
    calendar_id: str | None = Field(default=None, max_length=256)
    spreadsheet_id: str | None = Field(default=None, max_length=256)
    consent: WorkflowConsent = Field(default_factory=WorkflowConsent)
    confirmation_tokens: dict[ToolName, str] = Field(default_factory=dict)
    tool_hints: list[ToolName] = Field(default_factory=list, max_length=10)
    events: list[ScheduleEvent] = Field(default_factory=list, max_length=200)
    behaviors: list[BehavioralEvent] = Field(default_factory=list, max_length=1000)

    @field_validator("confirmation_tokens")
    @classmethod
    def _tokens_have_length(cls, value: dict[ToolName, str]) -> dict[ToolName, str]:
        for tool, token in value.items():
            if len(token) < 8 or len(token) > 128:
                raise ValueError(f"confirmation token for {tool.value} must be between 8 and 128 characters")
        return value


class ScrubbedInput(StrictModel):
    """Type-level proof that the user message passed through the PII scrubber."""

    text: str
    original_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pii_masked: int = Field(default=0, ge=0)
    safe: bool = True
    scrubber_version: str


class ToolBinding(StrictModel):
    """A validated tool call proposed by the LLM or deterministic rules."""

    name: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)
    rationale: str = Field(default="", max_length=512)
    risk: RiskLevel = RiskLevel.LOW
    requires_confirmation: bool = False
    confirmation_token: str | None = None

    @field_validator("arguments")
    @classmethod
    def _json_serialisable(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("tool arguments must be JSON serialisable") from exc
        return value


class ValidationGate(StrictModel):
    approved: bool = False
    decided_by: str = "system"
    reason: str = ""
    required_confirmations: list[ToolName] = Field(default_factory=list)


class ToolExecutionRecord(StrictModel):
    """Hash-only record of one tool execution (never stores raw inputs/outputs)."""

    name: ToolName
    success: bool
    started_at: datetime
    ended_at: datetime
    duration_ms: float = Field(ge=0)
    input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    carbon_gco2eq: float = Field(default=0.0, ge=0)
    degraded: bool = False


class TelemetrySummary(StrictModel):
    carbon_records: int = Field(default=0, ge=0)
    carbon_gco2eq: float = Field(default=0.0, ge=0)
    energy_kwh: float = Field(default=0.0, ge=0)
    duration_s: float = Field(default=0.0, ge=0)
    carbon_backend: str = "cpu_model"
    audit_events: int = Field(default=0, ge=0)


class AgentWorkflowState(StrictModel):
    """Persisted workflow state. No raw PII, no raw user text."""

    run_id: str = Field(min_length=1, max_length=128)
    phase: WorkflowPhase = WorkflowPhase.INPUT
    status: WorkflowStatus = WorkflowStatus.PENDING
    entity_id: str
    reference_time: datetime
    language: str = "fr"
    calendar_id: str | None = None
    spreadsheet_id: str | None = None
    consent: WorkflowConsent = Field(default_factory=WorkflowConsent)
    input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    scrubbed: ScrubbedInput | None = None
    load_assessment: LoadAssessment | None = None
    decision_rationale: str = ""
    bindings: list[ToolBinding] = Field(default_factory=list)
    validation: ValidationGate = Field(default_factory=ValidationGate)
    results: list[ToolExecutionRecord] = Field(default_factory=list)
    confirmation_challenges: dict[str, str] = Field(default_factory=dict)
    telemetry: TelemetrySummary = Field(default_factory=TelemetrySummary)
    answer: str = ""
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    trace: list[WorkflowPhase] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="before")
    @classmethod
    def _stamp_new(cls, data: Any) -> Any:
        """Stamp new states only; checkpointer reloads keep their stored timestamps."""
        if isinstance(data, dict) and "updated_at" not in data:
            now = datetime.now(timezone.utc)
            stamped = {**data, "updated_at": now}
            if "started_at" not in stamped:
                stamped["started_at"] = now
            return stamped
        return data


def new_workflow_state(request: WorkflowRequest) -> AgentWorkflowState:
    """Create an empty state without ever copying the raw message into it."""
    return AgentWorkflowState(
        run_id=request.run_id,
        entity_id=request.entity_id,
        reference_time=request.reference_time,
        language=request.language,
        calendar_id=request.calendar_id,
        spreadsheet_id=request.spreadsheet_id,
        consent=request.consent,
        input_sha256=canonical_digest(request.message),
        status=WorkflowStatus.RUNNING,
    )


@runtime_checkable
class StateStore(Protocol):
    def save(self, state: AgentWorkflowState) -> None: ...

    def load(self, run_id: str) -> AgentWorkflowState | None: ...


class InMemoryStateStore:
    """Thread-safe checkpointer for tests and single-process deployments."""

    def __init__(self) -> None:
        self._states: dict[str, AgentWorkflowState] = {}
        self._lock = threading.RLock()

    def save(self, state: AgentWorkflowState) -> None:
        with self._lock:
            self._states[state.run_id] = state.model_copy(deep=True)

    def load(self, run_id: str) -> AgentWorkflowState | None:
        with self._lock:
            state = self._states.get(run_id)
            return state.model_copy(deep=True) if state is not None else None


class JsonlStateStore:
    """Append-only JSONL checkpointer. Reads resolve to the latest state for a run."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def save(self, state: AgentWorkflowState) -> None:
        line = state.model_dump_json()
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                import os

                os.fsync(handle.fileno())

    def load(self, run_id: str) -> AgentWorkflowState | None:
        if not self.path.exists():
            return None
        with self._lock:
            for line in reversed(self.path.read_text(encoding="utf-8").splitlines()):
                try:
                    candidate = AgentWorkflowState.model_validate_json(line)
                except Exception:
                    continue
                if candidate.run_id == run_id:
                    return candidate
        return None


__all__ = [
    "AgentWorkflowState",
    "InMemoryStateStore",
    "JsonlStateStore",
    "RiskLevel",
    "ScrubbedInput",
    "StateStore",
    "TelemetrySummary",
    "ToolBinding",
    "ToolExecutionRecord",
    "ToolName",
    "ValidationGate",
    "WorkflowConsent",
    "WorkflowPhase",
    "WorkflowRequest",
    "WorkflowStatus",
    "new_workflow_state",
]
