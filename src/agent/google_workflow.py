"""Governed Google workflow: Input -> PII -> Load -> LLM -> Validation -> Tools.

This module is re-exported from :mod:`src.agent.graph` so the public entry point stays
stable. It is separate only to keep the legacy optimisation state machine readable.
The same asynchronous node functions power both the bounded offline executor and the
compiled LangGraph graph with a checkpointer.
"""

from __future__ import annotations

import asyncio
import hmac
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable

from pydantic import TypeAdapter

from src.agent.llm import LLMOutputError
from src.agent.llm_wrapper import LLMDecision, ResilientLLM, ToolSpec
from src.agent.state import (
    AgentWorkflowState,
    JsonlStateStore,
    ScrubbedInput,
    StateStore,
    TelemetrySummary,
    ToolBinding,
    ToolExecutionRecord,
    ToolName,
    ValidationGate,
    WorkflowPhase,
    WorkflowRequest,
    WorkflowStatus,
    new_workflow_state,
)
from src.config import Settings, get_settings
from src.domain import Constraints, FeatureVector
from src.governance.audit_logger import AuditActor, AuditLogger, canonical_digest
from src.governance.pii_scrubber import PIIGate, PIILeakError, PIIScrubber, ScrubbedEvent
from src.ml.feature_store import CognitiveLoadScorer, FeatureVectorEngine
from src.observability import get_logger
from src.telemetry.carbon_tracker import CarbonTracker
from src.tools.calendar_tools import (
    CalendarEventsInput,
    CalendarTools,
    FocusBlockInput,
    RescheduleEventInput,
    reschedule_confirmation_token,
)
from src.tools.google_common import GoogleToolError
from src.tools.sheets_tools import CognitiveLoadLogInput, SheetsTools, WellbeingMetricsInput

logger = get_logger(__name__)


@dataclass
class GoogleWorkflowContext:
    """Dependencies for the governed Calendar/Sheets agent workflow."""

    settings: Settings
    scrubber: PIIScrubber
    pii_gate: PIIGate
    feature_engine: FeatureVectorEngine
    scorer: CognitiveLoadScorer
    carbon: CarbonTracker
    audit: AuditLogger
    state_store: StateStore
    calendar: CalendarTools
    sheets: SheetsTools
    llm: ResilientLLM
    _scrubbed_events: dict[str, list[ScrubbedEvent]] = field(default_factory=dict)
    _vectors: dict[str, FeatureVector] = field(default_factory=dict)

    @classmethod
    def build(cls, settings: Settings | None = None, **overrides: Any) -> GoogleWorkflowContext:
        resolved = settings or get_settings()
        overrides = dict(overrides)
        if "carbon_tracker" in overrides and "carbon" not in overrides:
            overrides["carbon"] = overrides.pop("carbon_tracker")
        scrubber = overrides.get("scrubber") or PIIScrubber(resolved)
        gate = overrides.get("pii_gate") or PIIGate(scrubber)
        carbon = overrides.get("carbon") or overrides.get("carbon_tracker") or CarbonTracker(resolved)
        audit = overrides.get("audit") or AuditLogger(settings=resolved)
        defaults: dict[str, Any] = {
            "settings": resolved,
            "scrubber": scrubber,
            "pii_gate": gate,
            "feature_engine": FeatureVectorEngine(),
            "scorer": CognitiveLoadScorer(),
            "carbon": carbon,
            "audit": audit,
            "state_store": JsonlStateStore(resolved.workflow_state_path),
            "calendar": CalendarTools(
                resolved,
                scrubber=scrubber,
                pii_gate=gate,
                audit=audit,
                carbon_tracker=carbon,
            ),
            "sheets": SheetsTools(
                resolved,
                scrubber=scrubber,
                pii_gate=gate,
                audit=audit,
                carbon_tracker=carbon,
            ),
            "llm": ResilientLLM(
                resolved,
                scrubber=scrubber,
                pii_gate=gate,
                carbon_tracker=carbon,
            ),
        }
        defaults.update(overrides)
        return cls(**defaults)

    def connect_credentials(self) -> Any:
        """Run (or refresh) the OAuth consent flow with the active client secret."""

        return self.calendar._credentials.credentials()

    def invalidate(self) -> None:
        """Forget cached Google services after a GUI configuration change."""

        self.calendar.invalidate()
        self.sheets.invalidate()

    def tool_specs(self, request: WorkflowRequest) -> list[ToolSpec]:
        """Expose only tools for which request + deployment consent already exists."""
        specs: list[ToolSpec] = []
        if request.consent.calendar_read:
            specs.append(
                ToolSpec(
                    name=ToolName.CALENDAR_GET_EVENTS,
                    description="Read PII-scrubbed Google Calendar events in a bounded window.",
                    parameters=TypeAdapter(CalendarEventsInput).json_schema(),
                )
            )
        if request.consent.calendar_write and self.settings.google_calendar_write_consent:
            specs.extend(
                [
                    ToolSpec(
                        name=ToolName.CALENDAR_RESCHEDULE,
                        description="Move an existing event after explicit HMAC confirmation.",
                        parameters=TypeAdapter(RescheduleEventInput).json_schema(),
                    ),
                    ToolSpec(
                        name=ToolName.CALENDAR_CREATE_FOCUS_BLOCK,
                        description="Insert a protected Deep Work or Rest window with consent.",
                        parameters=TypeAdapter(FocusBlockInput).json_schema(),
                    ),
                ]
            )
        if request.consent.sheets_write and self.settings.google_sheets_write_consent:
            specs.extend(
                [
                    ToolSpec(
                        name=ToolName.SHEETS_LOG_COGNITIVE_LOAD,
                        description="Append timestamp, workload score, action and gCO2eq to Sheets.",
                        parameters=TypeAdapter(CognitiveLoadLogInput).json_schema(),
                    ),
                    ToolSpec(
                        name=ToolName.SHEETS_APPEND_WELLBEING,
                        description="Append wellbeing metrics and their carbon cost to Sheets.",
                        parameters=TypeAdapter(WellbeingMetricsInput).json_schema(),
                    ),
                ]
            )
        return specs


def _safe_text(ctx: GoogleWorkflowContext, text: str) -> str:
    """Never let an untrusted string reach state, telemetry or an API response."""
    if not text:
        return ""
    try:
        result = ctx.scrubber.scrub_text(text)
        return result.text if result.safe else "[redacted]"
    except Exception:
        return "[redacted]"


def _audit_actor(state: AgentWorkflowState) -> AuditActor:
    return AuditActor(kind="agent", id=state.entity_id)


async def input_node(
    state: AgentWorkflowState, ctx: GoogleWorkflowContext, request: WorkflowRequest
) -> AgentWorkflowState:
    """Validate the boundary: only a fingerprint of the raw message enters state."""
    state.phase = WorkflowPhase.INPUT
    state.status = WorkflowStatus.RUNNING
    ctx.state_store.save(state)
    return state


async def pii_scrubbing_node(
    state: AgentWorkflowState, ctx: GoogleWorkflowContext, request: WorkflowRequest
) -> AgentWorkflowState:
    """Scrub message and calendar events before any LLM/tool/state boundary."""
    state.phase = WorkflowPhase.PII_SCRUBBING
    result = ctx.scrubber.scrub_text(request.message)
    ctx.pii_gate.assert_clean(result)
    if not result.safe:
        state.status = WorkflowStatus.FAILED
        state.errors.append("PII verification failed before LLM boundary")
        return state
    state.scrubbed = ScrubbedInput(
        text=result.text,
        original_sha256=result.original_sha256,
        pii_masked=len(result.detections),
        safe=True,
        scrubber_version=result.scrubber_version,
    )
    scrubbed_events = ctx.scrubber.scrub_events(request.events)
    ctx.pii_gate.assert_clean(scrubbed_events)
    ctx._scrubbed_events[state.run_id] = list(scrubbed_events)
    ctx.audit.record(
        run_id=state.run_id,
        actor=_audit_actor(state),
        action="privacy.scrub",
        resource="workflow://input",
        decision="executed",
        reason="message and events tokenised before LLM/tool boundary",
        metadata={"pii_masked": len(result.detections), "event_count": len(scrubbed_events)},
        input_payload={"sha256": result.original_sha256},
        carbon_gco2eq=0.0,
    )
    return state


async def cognitive_load_node(
    state: AgentWorkflowState, ctx: GoogleWorkflowContext, request: WorkflowRequest
) -> AgentWorkflowState:
    """Compute the auditable 0-100 cognitive load score from scrubbed data."""
    state.phase = WorkflowPhase.COGNITIVE_LOAD
    events = [item.event for item in ctx._scrubbed_events.get(state.run_id, [])]
    constraints = Constraints.from_settings(ctx.settings)
    vector = ctx.feature_engine.compute(events, request.behaviors, request.reference_time, constraints)
    ctx._vectors[state.run_id] = vector
    state.load_assessment = ctx.scorer.score(vector, request.reference_time)
    return state


async def llm_decision_node(
    state: AgentWorkflowState, ctx: GoogleWorkflowContext, request: WorkflowRequest
) -> AgentWorkflowState:
    """Ask the LLM to bind only explicit, consented tools; scrub every output field."""
    state.phase = WorkflowPhase.LLM_DECISION
    if state.scrubbed is None:
        state.status = WorkflowStatus.FAILED
        state.errors.append("LLM decision reached before PII scrubbing")
        return state
    decision: LLMDecision = await ctx.llm.decide(
        state.scrubbed,
        available_tools=ctx.tool_specs(request),
        load_score=state.load_assessment.load_score if state.load_assessment else None,
        run_id=state.run_id,
        hints=request.tool_hints,
    )
    state.decision_rationale = _safe_text(ctx, decision.rationale)
    state.bindings = [
        binding.model_copy(update={"rationale": _safe_text(ctx, binding.rationale)})
        for binding in decision.bindings
    ]
    return state


def _binding_arguments(
    binding: ToolBinding,
    state: AgentWorkflowState,
    request: WorkflowRequest,
    ctx: GoogleWorkflowContext,
) -> dict[str, Any]:
    """Build strict tool arguments with safe defaults; never invent real identifiers."""
    args: dict[str, Any] = dict(binding.arguments)
    args.setdefault("run_id", state.run_id)
    if binding.name == ToolName.CALENDAR_GET_EVENTS:
        args.setdefault("time_min", state.reference_time.isoformat())
        args.setdefault("time_max", (state.reference_time + timedelta(days=1)).isoformat())
        args.setdefault("calendar_id", state.calendar_id)
    elif binding.name == ToolName.CALENDAR_RESCHEDULE:
        args.setdefault("calendar_id", state.calendar_id)
        args.setdefault("consent", request.consent.calendar_write)
        args.setdefault("confirmation_token", request.confirmation_tokens.get(binding.name))
    elif binding.name == ToolName.CALENDAR_CREATE_FOCUS_BLOCK:
        scrubbed_text = (state.scrubbed.text if state.scrubbed else "").lower()
        args.setdefault("kind", "rest" if "rest" in scrubbed_text or "repos" in scrubbed_text else "deep_work")
        args.setdefault("start", state.reference_time.isoformat())
        args.setdefault("end", (state.reference_time + timedelta(minutes=60)).isoformat())
        args.setdefault("calendar_id", state.calendar_id)
        kind = str(args["kind"])
        args.setdefault(
            "consent",
            request.consent.rest_window if kind == "rest" else request.consent.deep_work,
        )
    elif binding.name == ToolName.SHEETS_LOG_COGNITIVE_LOAD:
        args.setdefault("entity_id", state.entity_id)
        args.setdefault(
            "workload_score",
            state.load_assessment.load_score if state.load_assessment else 0.0,
        )
        args.setdefault("action_taken", state.decision_rationale or "agent workflow")
        args.setdefault("gco2eq", ctx.carbon.totals(state.run_id)["emissions_gco2eq"])
        args.setdefault("spreadsheet_id", state.spreadsheet_id)
        args.setdefault("consent", request.consent.sheets_write)
    elif binding.name == ToolName.SHEETS_APPEND_WELLBEING:
        vector = ctx._vectors.get(state.run_id)
        args.setdefault("entity_id", state.entity_id)
        args.setdefault("sleep_hours", vector.sleep_hours if vector else 7.5)
        args.setdefault("focus_minutes", (vector.focus_hours * 60) if vector else 0.0)
        args.setdefault("interruptions", vector.interruptions if vector else 0.0)
        args.setdefault("mood", vector.mood_proxy if vector else 3.5)
        args.setdefault("hrv_ms", vector.hrv_ms if vector else 65.0)
        args.setdefault("gco2eq", ctx.carbon.totals(state.run_id)["emissions_gco2eq"])
        args.setdefault("spreadsheet_id", state.spreadsheet_id)
        args.setdefault("consent", request.consent.sheets_write)
    return args


async def human_validation_node(
    state: AgentWorkflowState, ctx: GoogleWorkflowContext, request: WorkflowRequest
) -> AgentWorkflowState:
    """Human-in-the-loop gate: consent and HMAC confirmation before any write."""
    state.phase = WorkflowPhase.HUMAN_VALIDATION
    approved: list[ToolBinding] = []
    required: list[ToolName] = []
    for binding in state.bindings:
        name = binding.name
        args = _binding_arguments(binding, state, request, ctx)
        granted = True
        reason = "consent and validation passed"
        if name == ToolName.CALENDAR_GET_EVENTS:
            granted = bool(request.consent.calendar_read)
            reason = "calendar read consent required"
        elif name == ToolName.CALENDAR_RESCHEDULE:
            granted = bool(request.consent.calendar_write and ctx.settings.google_calendar_write_consent)
            if granted and ctx.settings.google_require_explicit_confirmation:
                try:
                    expected = reschedule_confirmation_token(
                        RescheduleEventInput.model_validate(args), ctx.settings
                    )
                except Exception:
                    granted = False
                    reason = "reschedule requires event_id and a valid new_start"
                else:
                    state.confirmation_challenges[name.value] = expected
                    supplied = request.confirmation_tokens.get(name)
                    if not supplied or not hmac.compare_digest(supplied, expected):
                        granted = False
                        reason = "explicit HMAC confirmation required before moving an event"
        elif name == ToolName.CALENDAR_CREATE_FOCUS_BLOCK:
            kind = str(args.get("kind", "deep_work"))
            flag = (
                ctx.settings.google_rest_window_consent
                if kind == "rest"
                else ctx.settings.google_deep_work_consent
            )
            request_flag = request.consent.rest_window if kind == "rest" else request.consent.deep_work
            granted = bool(
                request.consent.calendar_write
                and ctx.settings.google_calendar_write_consent
                and request_flag
                and flag
            )
            reason = f"{kind} window consent required"
        elif name in {ToolName.SHEETS_LOG_COGNITIVE_LOAD, ToolName.SHEETS_APPEND_WELLBEING}:
            granted = bool(request.consent.sheets_write and ctx.settings.google_sheets_write_consent)
            reason = "sheets write consent required"

        if granted:
            approved.append(binding.model_copy(update={"confirmation_token": args.get("confirmation_token")}))
            continue
        required.append(name)
        state.warnings.append(_safe_text(ctx, f"{name.value}: {reason}"))
        ctx.audit.record(
            run_id=state.run_id,
            actor=_audit_actor(state),
            action=f"validation.{name.value}",
            resource="workflow://tool-binding",
            decision="denied",
            reason=reason,
            metadata={"tool": name.value, "risk": binding.risk.value},
            carbon_gco2eq=0.0,
        )

    state.bindings = approved
    state.validation = ValidationGate.model_validate(
        {
            "approved": bool(approved),
            "decided_by": "human-in-the-loop",
            "reason": "all proposed tools approved" if approved else "no tool was approved",
            "required_confirmations": required,
        }
    )
    if required and not approved:
        state.status = WorkflowStatus.AWAITING_CONFIRMATION
    return state


async def _dispatch_tool(
    ctx: GoogleWorkflowContext,
    state: AgentWorkflowState,
    request: WorkflowRequest,
    binding: ToolBinding,
) -> dict[str, Any]:
    args = _binding_arguments(binding, state, request, ctx)
    if binding.name == ToolName.CALENDAR_GET_EVENTS:
        result = await ctx.calendar.get_events(CalendarEventsInput.model_validate(args))
    elif binding.name == ToolName.CALENDAR_RESCHEDULE:
        result = await ctx.calendar.reschedule_event(RescheduleEventInput.model_validate(args))
    elif binding.name == ToolName.CALENDAR_CREATE_FOCUS_BLOCK:
        result = await ctx.calendar.create_focus_block(FocusBlockInput.model_validate(args))
    elif binding.name == ToolName.SHEETS_LOG_COGNITIVE_LOAD:
        result = await ctx.sheets.log_cognitive_load(CognitiveLoadLogInput.model_validate(args))
    elif binding.name == ToolName.SHEETS_APPEND_WELLBEING:
        result = await ctx.sheets.append_wellbeing_metrics(WellbeingMetricsInput.model_validate(args))
    else:  # pragma: no cover - enum closure
        raise ValueError(f"unsupported tool: {binding.name}")
    return result.model_dump(mode="json")


async def tool_execution_node(
    state: AgentWorkflowState, ctx: GoogleWorkflowContext, request: WorkflowRequest
) -> AgentWorkflowState:
    """Execute approved bindings with hash-only records and safe degradation."""
    state.phase = WorkflowPhase.TOOL_EXECUTION
    for binding in state.bindings:
        started_at = datetime.now()
        carbon_before = ctx.carbon.totals(state.run_id)["emissions_gco2eq"]
        success = False
        degraded = False
        warnings: list[str] = []
        error: str | None = None
        result_payload: dict[str, Any] = {}
        try:
            result_payload = await _dispatch_tool(ctx, state, request, binding)
            raw_warnings = [str(item) for item in result_payload.get("warnings", [])]
            warnings = [_safe_text(ctx, item) for item in raw_warnings]
            degraded = bool(result_payload.get("degraded") or result_payload.get("consent_required"))
            success = not degraded and bool(
                result_payload.get("applied", result_payload.get("created", result_payload.get("appended", True)))
            )
            if not success:
                error = "; ".join(warnings) or "tool reported no effect"
        except Exception as exc:
            degraded = isinstance(exc, GoogleToolError)
            error = _safe_text(ctx, f"{type(exc).__name__}: {exc}")
            warnings.append(error)
            ctx.audit.record(
                run_id=state.run_id,
                actor=_audit_actor(state),
                action=f"tool.{binding.name.value}",
                resource="google://tool",
                decision="failed",
                reason=error,
                metadata={"tool": binding.name.value},
                carbon_gco2eq=0.0,
            )
        ended_at = datetime.now()
        carbon_after = ctx.carbon.totals(state.run_id)["emissions_gco2eq"]
        record = ToolExecutionRecord(
            name=binding.name,
            success=success,
            started_at=started_at,
            ended_at=ended_at,
            duration_ms=round((ended_at - started_at).total_seconds() * 1000, 3),
            input_sha256=canonical_digest(_binding_arguments(binding, state, request, ctx)),
            output_sha256=canonical_digest(result_payload),
            warnings=warnings,
            error=error,
            carbon_gco2eq=round(max(0.0, carbon_after - carbon_before), 6),
            degraded=degraded,
        )
        state.results.append(record)
        state.warnings.extend(warnings)
        if not success and not degraded:
            state.errors.append(_safe_text(ctx, f"{binding.name.value}: {error}"))
    if state.errors:
        state.status = WorkflowStatus.FAILED
    elif any(record.degraded for record in state.results):
        state.status = WorkflowStatus.DEGRADED
    return state


async def telemetry_node(
    state: AgentWorkflowState, ctx: GoogleWorkflowContext, request: WorkflowRequest
) -> AgentWorkflowState:
    """Persist carbon/audit totals, build a scrubbed answer and save checkpoint."""
    state.phase = WorkflowPhase.TELEMETRY
    totals = ctx.carbon.totals(state.run_id)
    audit_summary = ctx.audit.summary(state.run_id)
    state.telemetry = TelemetrySummary.model_validate(
        {
            "carbon_records": int(totals["records"]),
            "carbon_gco2eq": totals["emissions_gco2eq"],
            "energy_kwh": totals["energy_kwh"],
            "duration_s": totals["duration_s"],
            "carbon_backend": ctx.carbon.backend,
            "audit_events": int(audit_summary["records"]),
        }
    )
    if state.status == WorkflowStatus.AWAITING_CONFIRMATION:
        state.answer = _safe_text(
            ctx,
            "Action sensible: confirmation explicite requise avant toute modification.",
        )
    elif state.status == WorkflowStatus.FAILED:
        state.answer = _safe_text(ctx, "Exécution interrompue pour raisons de sécurité ou de validation.")
    else:
        pieces = [
            f"Run {state.run_id}",
            (
                f"Charge cognitive {state.load_assessment.load_score:.1f}/100"
                if state.load_assessment
                else "Charge cognitive non calculée"
            ),
            f"{len(state.results)} outil(s) exécuté(s)",
            f"{state.telemetry.carbon_gco2eq:.6f} gCO2eq",
        ]
        if state.validation.required_confirmations:
            pieces.append(
                "confirmation requise: " + ", ".join(t.value for t in state.validation.required_confirmations)
            )
        state.answer = _safe_text(ctx, " | ".join(pieces))
    if state.status not in {WorkflowStatus.AWAITING_CONFIRMATION, WorkflowStatus.FAILED}:
        state.status = (
            WorkflowStatus.DEGRADED
            if any(record.degraded for record in state.results)
            else WorkflowStatus.COMPLETED
        )
    state.phase = WorkflowPhase.DONE
    ctx.state_store.save(state)
    return state


GoogleNodeFn = Callable[[AgentWorkflowState, GoogleWorkflowContext, WorkflowRequest], Any]

GOOGLE_NODES: dict[WorkflowPhase, GoogleNodeFn] = {
    WorkflowPhase.INPUT: input_node,
    WorkflowPhase.PII_SCRUBBING: pii_scrubbing_node,
    WorkflowPhase.COGNITIVE_LOAD: cognitive_load_node,
    WorkflowPhase.LLM_DECISION: llm_decision_node,
    WorkflowPhase.HUMAN_VALIDATION: human_validation_node,
    WorkflowPhase.TOOL_EXECUTION: tool_execution_node,
    WorkflowPhase.TELEMETRY: telemetry_node,
}

GOOGLE_FLOW: dict[WorkflowPhase, WorkflowPhase] = {
    WorkflowPhase.INPUT: WorkflowPhase.PII_SCRUBBING,
    WorkflowPhase.PII_SCRUBBING: WorkflowPhase.COGNITIVE_LOAD,
    WorkflowPhase.COGNITIVE_LOAD: WorkflowPhase.LLM_DECISION,
    WorkflowPhase.LLM_DECISION: WorkflowPhase.HUMAN_VALIDATION,
    WorkflowPhase.HUMAN_VALIDATION: WorkflowPhase.TOOL_EXECUTION,
    WorkflowPhase.TOOL_EXECUTION: WorkflowPhase.TELEMETRY,
    WorkflowPhase.TELEMETRY: WorkflowPhase.DONE,
}


def _route_after_pii(state: AgentWorkflowState) -> WorkflowPhase:
    return WorkflowPhase.TELEMETRY if state.status == WorkflowStatus.FAILED else WorkflowPhase.COGNITIVE_LOAD


def _route_after_validation(state: AgentWorkflowState) -> WorkflowPhase:
    return WorkflowPhase.TOOL_EXECUTION if state.validation.approved else WorkflowPhase.TELEMETRY


GOOGLE_ROUTES: dict[WorkflowPhase, Callable[[AgentWorkflowState], WorkflowPhase]] = {
    WorkflowPhase.PII_SCRUBBING: _route_after_pii,
    WorkflowPhase.HUMAN_VALIDATION: _route_after_validation,
}


class GoogleWorkflowExecutor:
    """Bounded async executor using the same nodes that LangGraph compiles."""

    def __init__(self, ctx: GoogleWorkflowContext) -> None:
        self.ctx = ctx

    async def run(self, request: WorkflowRequest, max_steps: int = 20) -> AgentWorkflowState:
        state = new_workflow_state(request)
        self.ctx.state_store.save(state)
        current = WorkflowPhase.INPUT
        for _ in range(max_steps):
            with self.ctx.carbon.track("agent_node", current.value, request.run_id):
                try:
                    state = await GOOGLE_NODES[current](state, self.ctx, request)
                except (PIILeakError, ValueError, LLMOutputError, GoogleToolError) as exc:
                    state.errors.append(_safe_text(self.ctx, f"{current.value} failed: {type(exc).__name__}: {exc}"))
                    state.status = WorkflowStatus.FAILED
                    state.phase = WorkflowPhase.FAILED
                except Exception as exc:  # pragma: no cover - defensive isolation
                    state.errors.append(f"{current.value} failed: {type(exc).__name__}")
                    state.status = WorkflowStatus.FAILED
                    state.phase = WorkflowPhase.FAILED
            state.trace.append(current)
            self.ctx.state_store.save(state)
            if (
                current in {WorkflowPhase.DONE, WorkflowPhase.TELEMETRY}
                or state.status == WorkflowStatus.FAILED
            ):
                if current != WorkflowPhase.TELEMETRY and state.phase != WorkflowPhase.DONE:
                    current = WorkflowPhase.TELEMETRY
                    continue
                break
            current = GOOGLE_ROUTES[current](state) if current in GOOGLE_ROUTES else GOOGLE_FLOW[current]
        else:  # pragma: no cover - defensive loop bound
            state.errors.append("workflow exceeded maximum step budget")
            state.status = WorkflowStatus.FAILED
        return state


def build_google_langgraph(ctx: GoogleWorkflowContext, request: WorkflowRequest) -> Any:
    """Compile the governed LangGraph state machine with an in-memory checkpointer."""
    from langgraph.graph import END, StateGraph  # type: ignore[import-not-found]

    builder: Any = StateGraph(dict)

    for phase, node in GOOGLE_NODES.items():

        async def wrapped(state: dict[str, Any], fn: GoogleNodeFn = node) -> dict[str, Any]:
            converted = AgentWorkflowState.model_validate(state)
            result = await fn(converted, ctx, request)
            return result.model_dump(mode="json")

        builder.add_node(phase.value, wrapped)

    builder.set_entry_point(WorkflowPhase.INPUT.value)
    builder.add_edge(WorkflowPhase.INPUT.value, WorkflowPhase.PII_SCRUBBING.value)
    builder.add_conditional_edges(
        WorkflowPhase.PII_SCRUBBING.value,
        lambda s: (
            WorkflowPhase.TELEMETRY.value
            if s.get("status") == WorkflowStatus.FAILED.value
            else WorkflowPhase.COGNITIVE_LOAD.value
        ),
        {
            WorkflowPhase.TELEMETRY.value: WorkflowPhase.TELEMETRY.value,
            WorkflowPhase.COGNITIVE_LOAD.value: WorkflowPhase.COGNITIVE_LOAD.value,
        },
    )
    builder.add_edge(WorkflowPhase.COGNITIVE_LOAD.value, WorkflowPhase.LLM_DECISION.value)
    builder.add_edge(WorkflowPhase.LLM_DECISION.value, WorkflowPhase.HUMAN_VALIDATION.value)
    builder.add_conditional_edges(
        WorkflowPhase.HUMAN_VALIDATION.value,
        lambda s: (
            WorkflowPhase.TOOL_EXECUTION.value
            if s.get("validation", {}).get("approved")
            else WorkflowPhase.TELEMETRY.value
        ),
        {
            WorkflowPhase.TOOL_EXECUTION.value: WorkflowPhase.TOOL_EXECUTION.value,
            WorkflowPhase.TELEMETRY.value: WorkflowPhase.TELEMETRY.value,
        },
    )
    builder.add_edge(WorkflowPhase.TOOL_EXECUTION.value, WorkflowPhase.TELEMETRY.value)
    builder.add_edge(WorkflowPhase.TELEMETRY.value, END)

    try:  # LangGraph versions differ; persistence also happens in ctx.state_store.
        from langgraph.checkpoint.memory import MemorySaver  # type: ignore[import-not-found]

        return builder.compile(checkpointer=MemorySaver())
    except Exception:  # pragma: no cover - depends on optional dependency version
        return builder.compile()


__all__ = [
    "GOOGLE_FLOW",
    "GOOGLE_NODES",
    "GOOGLE_ROUTES",
    "GoogleNodeFn",
    "GoogleWorkflowContext",
    "GoogleWorkflowExecutor",
    "build_google_langgraph",
    "cognitive_load_node",
    "human_validation_node",
    "input_node",
    "llm_decision_node",
    "pii_scrubbing_node",
    "telemetry_node",
    "tool_execution_node",
]
