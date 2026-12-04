"""Shared, strictly typed domain models used across every pipeline stage."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.config import Settings, get_settings


class StrictModel(BaseModel):
    """Base model: reject unknown fields to prevent silent payload injection."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, populate_by_name=True)


EventCategory = Literal["meeting", "focus", "break", "personal", "travel", "other"]
BehaviorKind = Literal[
    "sleep_hours", "focus_minutes", "interruptions", "mood", "hrv_ms", "screen_minutes"
]
Severity = Literal["low", "moderate", "high", "critical"]


class ScheduleEvent(StrictModel):
    id: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=512)
    start: datetime
    end: datetime
    attendees: list[str] = Field(default_factory=list, max_length=200)
    location: str | None = Field(default=None, max_length=512)
    description: str | None = Field(default=None, max_length=4096)
    category: EventCategory = "meeting"
    priority: int = Field(default=3, ge=1, le=5)  # 1 = must keep, 5 = easily moved
    source: str = Field(default="calendar", min_length=1, max_length=64)

    @model_validator(mode="after")
    def _check_window(self) -> ScheduleEvent:
        if self.end <= self.start:
            raise ValueError("end must be strictly after start")
        if self.end - self.start > timedelta(hours=24):
            raise ValueError("event duration cannot exceed 24 hours")
        return self

    @property
    def duration_minutes(self) -> float:
        return (self.end - self.start).total_seconds() / 60.0

    def moved(self, new_start: datetime) -> ScheduleEvent:
        return self.model_copy(update={"start": new_start, "end": new_start + (self.end - self.start)})


class BehavioralEvent(StrictModel):
    ts: datetime
    kind: BehaviorKind
    value: float
    source: str = Field(default="wearable", min_length=1, max_length=64)

    @field_validator("value")
    @classmethod
    def _finite(cls, value: float) -> float:
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("value must be finite")
        return value


class TimeWindow(StrictModel):
    start: time
    end: time
    label: str = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def _check(self) -> TimeWindow:
        if self.end <= self.start:
            raise ValueError("protected window end must be after start")
        return self


class Constraints(StrictModel):
    """Hard guardrails. These are policy, not recommendations."""

    max_work_hours: float = Field(default=8.0, gt=0, le=24)
    min_break_minutes: int = Field(default=15, ge=0, le=180)
    max_consecutive_meeting_minutes: int = Field(default=120, ge=15, le=480)
    earliest_start: time = time(8, 0)
    latest_end: time = time(19, 0)
    protected_windows: list[TimeWindow] = Field(default_factory=list, max_length=50)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> Constraints:
        settings = settings or get_settings()
        return cls(
            max_work_hours=settings.max_daily_work_hours,
            min_break_minutes=settings.min_break_minutes,
            max_consecutive_meeting_minutes=settings.max_consecutive_meeting_minutes,
        )

    @model_validator(mode="after")
    def _check_bounds(self) -> Constraints:
        if self.earliest_start >= self.latest_end:
            raise ValueError("earliest_start must be before latest_end")
        return self


class FeatureVector(StrictModel):
    meeting_hours: float = 0.0
    focus_hours: float = 0.0
    consecutive_meeting_hours: float = 0.0
    max_consecutive_minutes: float = 0.0
    context_switches: float = 0.0
    short_gaps: float = 0.0
    recovery_minutes: float = 0.0
    after_hours_minutes: float = 0.0
    fragmentation_index: float = 0.0
    sleep_hours: float = 7.5
    interruptions: float = 0.0
    mood_proxy: float = 3.5
    hrv_ms: float = 65.0
    screen_minutes: float = 0.0
    scheduled_hours: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {name: float(value) for name, value in self.model_dump().items()}


class ScoredFactor(StrictModel):
    name: str
    label: str
    category: Literal["schedule", "behavioral", "recovery"]
    weight: float
    observed: float
    baseline: float
    contribution: float  # signed points added to the cognitive load score
    evidence: str


class LoadAssessment(StrictModel):
    load_score: float = Field(ge=0, le=100)
    severity: Severity
    factors: list[ScoredFactor]
    baseline_model_version: str
    computed_at: datetime
    notes: list[str] = Field(default_factory=list)


class Action(StrictModel):
    action_type: Literal["reschedule", "add_break", "protect_focus", "decline", "keep"]
    event_id: str
    reason: str = Field(min_length=1, max_length=1024)
    original_start: datetime | None = None
    original_end: datetime | None = None
    new_start: datetime | None = None
    new_end: datetime | None = None
    minutes_delta: float = 0.0


class OptimizationPlan(StrictModel):
    events: list[ScheduleEvent]
    actions: list[Action]
    feasible: bool
    violations_resolved: int
    warnings: list[str] = Field(default_factory=list)
    algorithm: str = "constraint-aware-greedy-v1"


class Recommendation(StrictModel):
    run_id: str
    title: str
    actions: list[Action]
    before: LoadAssessment
    after: LoadAssessment
    explanation: str
    factors: list[ScoredFactor]
    counterfactual: str
    guardrails_passed: bool
    warnings: list[str] = Field(default_factory=list)
    method: str = "additive-linear-attribution-v1"


class CheckResult(StrictModel):
    name: str
    passed: bool
    details: str = ""
    severity: Literal["error", "warning"] = "error"
    observed_value: Any | None = None


class QualityReport(StrictModel):
    source: str
    passed: bool
    checks: list[CheckResult]
    row_count: int
    evaluated_at: datetime
    transformer_version: str = "quality-1.0.0"

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [check for check in self.checks if not check.passed and check.severity == "error"]


class CarbonRecord(StrictModel):
    operation: str
    node: str
    run_id: str
    duration_s: float
    cpu_time_s: float
    energy_kwh: float
    emissions_gco2eq: float
    source: Literal["codecarbon", "cpu_model"]
    model: str | None = None
    recorded_at: datetime

    def to_facet(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "node": self.node,
            "duration_s": round(self.duration_s, 6),
            "energy_kwh": round(self.energy_kwh, 9),
            "emissions_gco2eq": round(self.emissions_gco2eq, 6),
            "measurement_source": self.source,
        }
