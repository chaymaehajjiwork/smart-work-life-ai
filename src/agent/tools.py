"""Deterministic, capability-constrained scheduling tools.

The optimizer is a constraint-aware greedy scheduler with hard guardrails:
* no event outside the agreed working window or inside a protected window;
* no overlapping events;
* no uninterrupted work streak longer than ``max_consecutive_meeting_minutes``;
* minimum break length between split streaks.

The tool layer accepts only PII-scrubbed, validated payloads and exposes an explicit
allow-list; there is no generic code-execution or raw-data tool.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Sequence

from pydantic import Field, TypeAdapter

from src.domain import Action, Constraints, OptimizationPlan, ScheduleEvent, StrictModel
from src.governance.pii_scrubber import PIIGate, ScrubbedEvent

_MOVABLE = frozenset({"meeting", "focus"})
_GRID_MINUTES = 15


def _naive(value: datetime) -> datetime:
    return value.replace(tzinfo=None) if value.tzinfo is not None else value


def _overlaps(a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime) -> bool:
    return a_start < b_end and b_start < a_end


def _protected_windows(constraints: Constraints, day: datetime.date) -> list[tuple[datetime, datetime, str]]:
    return [
        (
            datetime.combine(day, window.start),
            datetime.combine(day, window.end),
            window.label,
        )
        for window in constraints.protected_windows
    ]


def _streak_limit(constraints: Constraints) -> float:
    return float(max(constraints.min_break_minutes, 1))


def _work_runs(
    work_events: Sequence[ScheduleEvent], constraints: Constraints
) -> list[tuple[datetime, datetime]]:
    ordered = sorted(work_events, key=lambda event: (event.start, event.id))
    runs: list[tuple[datetime, datetime]] = []
    for event in ordered:
        if not runs or (event.start - runs[-1][1]).total_seconds() / 60 >= _streak_limit(constraints):
            runs.append((event.start, event.end))
        else:
            runs[-1] = (runs[-1][0], max(runs[-1][1], event.end))
    return runs


class BreakScheduler:
    """Inserts recovery gaps into feasible schedules without breaking guardrails."""

    def recommend_breaks(
        self, events: Sequence[ScheduleEvent], constraints: Constraints, day: datetime.date
    ) -> list[ScheduleEvent]:
        if constraints.min_break_minutes <= 0:
            return []
        work = sorted(
            (event for event in events if event.category in _MOVABLE),
            key=lambda event: (event.start, event.id),
        )
        protected = _protected_windows(constraints, day)
        breaks: list[ScheduleEvent] = []
        minimum = max(constraints.min_break_minutes, 15)
        for previous, current in zip(work, work[1:]):
            gap = (current.start - previous.end).total_seconds() / 60
            run_minutes = (previous.end - previous.start).total_seconds() / 60
            if gap < minimum or run_minutes < 60:
                continue
            length = float(min(gap, minimum))
            start = previous.end
            end = start + timedelta(minutes=length)
            if any(_overlaps(start, end, p_start, p_end) for p_start, p_end, _ in protected):
                continue
            if any(_overlaps(start, end, event.start, event.end) for event in events):
                continue
            breaks.append(
                ScheduleEvent(
                    id=f"auto-break-{day.isoformat()}-{len(breaks) + 1}",
                    title="Protected recovery break",
                    start=start,
                    end=end,
                    category="break",
                    priority=1,
                    source="guardrail",
                )
            )
        return breaks


class CalendarOptimizer:
    """Greedy, deterministic re-scheduling under hard temporal constraints."""

    def optimize(
        self,
        events: Sequence[ScrubbedEvent],
        constraints: Constraints,
        reference_time: datetime,
    ) -> OptimizationPlan:
        day = _naive(reference_time).date()
        source_events = [item.event for item in events if item.safe]
        movable = sorted(
            (event for event in source_events if event.category in _MOVABLE),
            key=lambda event: (event.priority, _naive(event.start), event.id),
        )
        fixed = [event for event in source_events if event.category not in _MOVABLE]
        window_start = datetime.combine(day, constraints.earliest_start)
        window_end = datetime.combine(day, constraints.latest_end)
        timeline: list[ScheduleEvent] = []
        actions: list[Action] = []
        warnings: list[str] = []

        for event in movable:
            duration = event.duration_minutes
            original_start = _naive(event.start)
            original_end = original_start + timedelta(minutes=duration)
            if duration > (window_end - window_start).total_seconds() / 60:
                warnings.append(f"{event.id}: duration exceeds working window")
                continue
            candidates = self._candidates(original_start, duration, window_start, window_end)
            placed: ScheduleEvent | None = None
            for candidate in candidates:
                trial = event.model_copy(
                    update={"start": candidate, "end": candidate + timedelta(minutes=duration)}
                )
                if self._feasible(timeline + [trial], fixed, constraints, day):
                    placed = trial
                    break
            if placed is None:
                warnings.append(f"{event.id}: no feasible slot within guardrails")
                continue
            timeline.append(placed)
            if placed.start != original_start:
                actions.append(
                    Action(
                        action_type="reschedule",
                        event_id=event.id,
                        reason="Moved to satisfy working-window, recovery and protected-time constraints.",
                        original_start=original_start,
                        original_end=original_end,
                        new_start=placed.start,
                        new_end=placed.end,
                        minutes_delta=round((placed.start - original_start).total_seconds() / 60, 3),
                    )
                )

        breaks = BreakScheduler().recommend_breaks(timeline, constraints, day)
        for break_event in breaks:
            timeline.append(break_event)
            actions.append(
                Action(
                    action_type="add_break",
                    event_id=break_event.id,
                    reason=f"Inserted {int(break_event.duration_minutes)} min of recovery after a long work streak.",
                    new_start=break_event.start,
                    new_end=break_event.end,
                )
            )

        all_events = sorted(timeline + fixed, key=lambda event: (event.start, event.id))
        feasible = not warnings and self._feasible(all_events, [], constraints, day)
        return OptimizationPlan(
            events=all_events,
            actions=actions,
            feasible=feasible,
            violations_resolved=sum(1 for action in actions if action.action_type == "reschedule"),
            warnings=warnings,
        )

    @staticmethod
    def _candidates(
        original: datetime, duration: float, window_start: datetime, window_end: datetime
    ) -> list[datetime]:
        candidates: set[datetime] = set()
        latest_start = window_end - timedelta(minutes=duration)
        if window_start <= original <= latest_start:
            candidates.add(original)
        cursor = window_start
        while cursor <= latest_start:
            candidates.add(cursor)
            cursor += timedelta(minutes=_GRID_MINUTES)
        return sorted(candidates, key=lambda candidate: (abs((candidate - original).total_seconds()), candidate))

    @staticmethod
    def _feasible(
        timeline: Sequence[ScheduleEvent],
        fixed: Sequence[ScheduleEvent],
        constraints: Constraints,
        day: datetime.date,
    ) -> bool:
        ordered = sorted(timeline, key=lambda event: (event.start, event.id))
        protected = _protected_windows(constraints, day)
        previous_end: datetime | None = None
        for event in ordered:
            if event.start.date() != day or event.end <= event.start:
                return False
            if event.start.time() < constraints.earliest_start or event.end.time() > constraints.latest_end:
                return False
            if any(_overlaps(event.start, event.end, ps, pe) for ps, pe, _ in protected):
                return False
            if any(_overlaps(event.start, event.end, f.start, f.end) for f in fixed):
                return False
            if previous_end is not None and event.start < previous_end:
                return False
            previous_end = event.end
        work = [event for event in ordered if event.category in _MOVABLE]
        return all(
            (end - start).total_seconds() / 60 <= constraints.max_consecutive_meeting_minutes + 1e-6
            for start, end in _work_runs(work, constraints)
        )


def validate_plan(plan: OptimizationPlan, constraints: Constraints, day: datetime.date) -> list[str]:
    """Independent post-condition check used by the LangGraph guardrail node."""
    violations: list[str] = []
    if not CalendarOptimizer._feasible(plan.events, [], constraints, day):
        violations.append("plan violates temporal guardrails")
    plan_ids = {event.id for event in plan.events}
    for action in plan.actions:
        if action.event_id not in plan_ids:
            violations.append(f"action references unknown event {action.event_id}")
        if action.action_type == "reschedule" and (action.new_start is None or action.new_end is None):
            violations.append(f"reschedule action {action.event_id} has no target window")
    if not plan.feasible and not plan.warnings:
        violations.append("plan marked infeasible without diagnostic warnings")
    return violations


class CalendarToolArgs(StrictModel):
    events: list[ScrubbedEvent]
    constraints: Constraints
    reference_time: datetime
    quality_passed: bool = Field(default=True)
    entity_id: str = "anonymous"


class ToolResult(StrictModel):
    tool: str
    success: bool
    data: dict[str, Any]
    errors: list[str] = []
    duration_ms: float = 0.0


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[StrictModel]
    handler: Callable[[StrictModel], Any]
    required_scope: str = "agent"


class ToolRegistry:
    """Allow-list tool dispatcher with typed inputs and privacy preconditions."""

    FORBIDDEN = frozenset({"system.exec", "pii.reveal", "db.raw_query", "network.fetch"})

    def __init__(self) -> None:
        self._gate = PIIGate()
        self._tools: dict[str, ToolSpec] = {
            "calendar.optimize": ToolSpec(
                name="calendar.optimize",
                description="Re-plan a day under hard work-time and recovery constraints.",
                input_model=CalendarToolArgs,
                handler=self._calendar_optimize,
            )
        }

    def specs(self) -> list[dict[str, str]]:
        return [
            {"name": spec.name, "description": spec.description, "input_schema": spec.input_model.model_json_schema()}
            for spec in self._tools.values()
        ]

    def invoke(self, name: str, arguments: dict[str, Any], scope: str = "agent") -> ToolResult:
        started = time.perf_counter()
        if name in self.FORBIDDEN or name not in self._tools:
            return ToolResult(tool=name, success=False, data={}, errors=["tool is not allowed"],
                              duration_ms=round((time.perf_counter() - started) * 1000, 3))
        spec = self._tools[name]
        if scope != spec.required_scope:
            return ToolResult(tool=name, success=False, data={}, errors=["scope denied"],
                              duration_ms=round((time.perf_counter() - started) * 1000, 3))
        try:
            args = TypeAdapter(spec.input_model).validate_python(arguments)
            assert isinstance(args, CalendarToolArgs)
            self._gate.assert_clean(args.events)
            if not args.quality_passed:
                raise ValueError("input data failed quality validation")
            plan = spec.handler(args)
            return ToolResult(
                tool=name,
                success=True,
                data=plan.model_dump(mode="json"),
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
            )
        except Exception as exc:
            return ToolResult(
                tool=name,
                success=False,
                data={},
                errors=[f"{type(exc).__name__}: {exc}"][:1],
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
            )

    @staticmethod
    def _calendar_optimize(args: CalendarToolArgs) -> OptimizationPlan:
        return CalendarOptimizer().optimize(args.events, args.constraints, args.reference_time)
