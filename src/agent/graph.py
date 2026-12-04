"""LangGraph state machine with deterministic routing and tool-calling constraints.

Stages: ingest -> quality gate -> PII gate -> features -> retrieval -> planning ->
guardrail repair loop -> explainability -> finalise.

The same node functions and routing table power both the compiled LangGraph graph and
the dependency-free executor used in CI/air-gapped deployments. No node can call an
LLM or a vector store before the PII gate has succeeded.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Literal, TypedDict, cast

from pydantic import Field

from src.agent.google_workflow import (
    GOOGLE_FLOW,
    GOOGLE_NODES,
    GOOGLE_ROUTES,
    GoogleWorkflowContext,
    GoogleWorkflowExecutor,
    build_google_langgraph,
    cognitive_load_node,
    human_validation_node,
    input_node,
    llm_decision_node,
    pii_scrubbing_node,
    telemetry_node,
    tool_execution_node,
)
from src.agent.llm import LLMClient
from src.agent.tools import ToolRegistry, validate_plan
from src.config import Settings, get_settings
from src.domain import (
    BehavioralEvent,
    Constraints,
    FeatureVector,
    LoadAssessment,
    OptimizationPlan,
    QualityReport,
    Recommendation,
    ScheduleEvent,
    StrictModel,
)
from src.governance.pii_scrubber import PIIGate, PIIScrubber, ScrubbedEvent, assert_no_pii
from src.governance.quality import QualityValidator, default_schedule_suite
from src.ml.feature_store import CognitiveLoadScorer, FeatureVectorEngine, SQLiteFeatureStore
from src.ml.xai_explainer import ExplainabilityReport, XAIExplainer
from src.observability import get_logger, log_event
from src.telemetry.carbon_tracker import CarbonTracker
from src.vector.store import VectorHit, build_vector_store

logger = get_logger(__name__)


class AgentRequest(StrictModel):
    run_id: str
    reference_time: datetime
    events: list[ScheduleEvent] = Field(default_factory=list, max_length=500)
    behaviors: list[BehavioralEvent] = Field(default_factory=list, max_length=2000)
    constraints: Constraints
    entity_id: str = "anonymous"
    language: Literal["en", "fr"] = "en"


class AgentState(TypedDict, total=False):
    request: AgentRequest
    errors: list[str]
    warnings: list[str]
    halt: bool
    retry_plan: bool
    repair_count: int
    quality: QualityReport
    scrubbed_events: list[ScrubbedEvent]
    vector: FeatureVector
    before: LoadAssessment
    retrieved: list[VectorHit]
    plan: OptimizationPlan
    after: LoadAssessment
    explanation: ExplainabilityReport
    recommendation: Recommendation
    trace: list[str]


@dataclass
class AgentContext:
    """Dependencies injected into every node (FastAPI app state owns this object)."""

    settings: Settings
    scrubber: PIIScrubber
    pii_gate: PIIGate
    quality_validator: QualityValidator
    feature_engine: FeatureVectorEngine
    scorer: CognitiveLoadScorer
    feature_store: SQLiteFeatureStore | None
    vector_store: Any
    embedding: Any
    tool_registry: ToolRegistry
    explainer: XAIExplainer
    carbon_tracker: CarbonTracker
    lineage: Any | None = None
    llm: LLMClient | None = None

    @classmethod
    def build(cls, settings: Settings | None = None, **overrides: Any) -> AgentContext:
        from src.governance.data_lineage import LineageTracker
        from src.vector.store import build_embedding_provider

        settings = settings or get_settings()
        embedding = build_embedding_provider(settings)
        defaults: dict[str, Any] = {
            "settings": settings,
            "scrubber": PIIScrubber(settings),
            "pii_gate": PIIGate(PIIScrubber(settings)),
            "quality_validator": QualityValidator(),
            "feature_engine": FeatureVectorEngine(),
            "scorer": CognitiveLoadScorer(),
            "feature_store": SQLiteFeatureStore(settings=settings),
            "vector_store": build_vector_store(settings, embedding),
            "embedding": embedding,
            "tool_registry": ToolRegistry(),
            "explainer": XAIExplainer(),
            "carbon_tracker": CarbonTracker(settings),
            "lineage": LineageTracker(settings=settings),
            "llm": None,
        }
        defaults.update(overrides)
        return cls(**defaults)


NodeFn = Callable[[AgentState, AgentContext], AgentState]


def ingest_node(state: AgentState, ctx: AgentContext) -> AgentState:
    request = state["request"]
    report = ctx.quality_validator.validate(
        [event.model_dump(mode="json") for event in request.events],
        default_schedule_suite(),
        "calendar.ingest",
    )
    state["quality"] = report
    state.setdefault("errors", [])
    state.setdefault("warnings", [])
    if not report.passed:
        state["errors"].append("incoming schedule failed data quality validation")
        state["halt"] = True
    if ctx.lineage is not None:
        ctx.lineage.record(
            transformer="agent.ingest",
            version="1.0.0",
            source=request.entity_id,
            inputs=[f"calendar://{request.entity_id}"],
            outputs=["quality://validated-events"],
            quality=report,
            run_id=request.run_id,
            metadata={"event_count": len(request.events), "behavior_count": len(request.behaviors)},
        )
    return state


def pii_node(state: AgentState, ctx: AgentContext) -> AgentState:
    request = state["request"]
    scrubbed = ctx.scrubber.scrub_events(request.events)
    ctx.pii_gate.assert_clean(scrubbed)
    if not all(item.safe for item in scrubbed):
        state["errors"].append("PII verification failed before LLM/vector boundary")
        state["halt"] = True
        return state
    state["scrubbed_events"] = scrubbed
    ctx.lineage and ctx.lineage.record(
        transformer="governance.pii_scrubber",
        version=ctx.scrubber.VERSION,
        source=request.entity_id,
        inputs=["quality://validated-events"],
        outputs=["scrubbed://events"],
        quality=state["quality"],
        run_id=request.run_id,
        metadata={
            "ner_backend": ctx.scrubber._ner.backend,
            "tokens_issued": sum(len(result.detections) for item in scrubbed for result in item.report.results.values()),
        },
    )
    return state


def feature_node(state: AgentState, ctx: AgentContext) -> AgentState:
    request = state["request"]
    vector = ctx.feature_engine.compute(
        [item.event for item in state["scrubbed_events"]],
        request.behaviors,
        request.reference_time,
        request.constraints,
    )
    assessment = ctx.scorer.score(vector, request.reference_time)
    state["vector"] = vector
    state["before"] = assessment
    if ctx.feature_store is not None:
        ctx.feature_store.write(request.entity_id, request.reference_time, vector)
    if ctx.lineage is not None:
        ctx.lineage.record(
            transformer="features.cognitive_load",
            version=assessment.baseline_model_version,
            source=request.entity_id,
            inputs=["scrubbed://events", "stream://behaviors"],
            outputs=[f"feature://{request.entity_id}/cognitive_load"],
            quality=state["quality"],
            run_id=request.run_id,
            metadata={"load_score": assessment.load_score, "severity": assessment.severity},
        )
    return state


def retrieve_node(state: AgentState, ctx: AgentContext) -> AgentState:
    request = state["request"]
    query = " ".join(item.event.title for item in state["scrubbed_events"])
    query = f"{query} break recovery focus policy cognitive load"
    vector = ctx.embedding.embed([query])[0]
    hits = ctx.vector_store.search(query, vector, top_k=5)
    for hit in hits:
        if hit.metadata.get("pii_scrubbed") != "true":
            raise ValueError(f"retrieved unscrubbed chunk: {hit.id}")
    state["retrieved"] = hits
    return state


def plan_node(state: AgentState, ctx: AgentContext) -> AgentState:
    request = state["request"]
    result = ctx.tool_registry.invoke(
        "calendar.optimize",
        {
            "events": state["scrubbed_events"],
            "constraints": request.constraints,
            "reference_time": request.reference_time,
            "quality_passed": state["quality"].passed,
            "entity_id": request.entity_id,
        },
    )
    if not result.success:
        state["errors"].extend(result.errors)
        state["halt"] = True
        return state
    state["plan"] = OptimizationPlan.model_validate(result.data)
    state["retry_plan"] = False
    return state


def guardrail_node(state: AgentState, ctx: AgentContext) -> AgentState:
    request = state["request"]
    day = request.reference_time.date()
    plan = state["plan"]
    violations = validate_plan(plan, request.constraints, day)
    for action in plan.actions:
        try:
            assert_no_pii(action.reason)
        except ValueError:
            violations.append(f"PII detected in generated action {action.event_id}")
    for event in plan.events:
        try:
            assert_no_pii(event.title)
        except ValueError:
            violations.append(f"PII detected in generated event {event.id}")
    state.setdefault("warnings", []).extend(plan.warnings)
    if violations:
        repairs = int(state.get("repair_count", 0))
        if repairs < ctx.settings.max_plan_iterations:
            state["repair_count"] = repairs + 1
            state["retry_plan"] = True
            state["warnings"].extend(violations)
            log_event(logger, "guardrail.repair", run_id=request.run_id, violations=violations, attempt=repairs + 1)
        else:
            state["errors"].extend(violations)
            state["halt"] = True
    else:
        state["retry_plan"] = False
    if ctx.lineage is not None:
        ctx.lineage.record(
            transformer="agent.guardrails",
            version="guardrails-1.0.0",
            source=request.entity_id,
            inputs=["plan://draft"],
            outputs=["plan://validated"],
            quality=state["quality"],
            run_id=request.run_id,
            metadata={
                "violations": violations,
                "policy_fingerprint": ctx.settings.guardrail_fingerprint(),
                "repairs": state.get("repair_count", 0),
            },
        )
    return state


def explain_node(state: AgentState, ctx: AgentContext) -> AgentState:
    request = state["request"]
    plan = state["plan"]
    after_vector = ctx.feature_engine.compute(plan.events, request.behaviors, request.reference_time, request.constraints)
    after = ctx.scorer.score(after_vector, datetime.now(timezone.utc))
    report = ctx.explainer.explain(after, request.language)
    state["after"] = after
    state["explanation"] = report
    state["recommendation"] = Recommendation(
        run_id=request.run_id,
        title=report.summary,
        actions=plan.actions,
        before=state["before"],
        after=after,
        explanation=" ".join(report.bullet_points),
        factors=after.factors,
        counterfactual=report.counterfactual,
        guardrails_passed=not state["errors"] and plan.feasible,
        warnings=list(state.get("warnings", [])),
        method=report.method,
    )
    return state


def finalize_node(state: AgentState, ctx: AgentContext) -> AgentState:
    state.setdefault("errors", [])
    log_event(
        logger,
        "agent.finalized",
        run_id=state["request"].run_id,
        success=bool(state.get("recommendation")) and not state["errors"],
        stages=state.get("trace", []),
    )
    return state


NODES: dict[str, NodeFn] = {
    "ingest": ingest_node,
    "pii": pii_node,
    "features": feature_node,
    "retrieve": retrieve_node,
    "plan": plan_node,
    "guardrail": guardrail_node,
    "explain": explain_node,
    "finalize": finalize_node,
}

FLOW: dict[str, str] = {
    "ingest": "pii",
    "pii": "features",
    "features": "retrieve",
    "retrieve": "plan",
    "plan": "guardrail",
    "guardrail": "explain",
    "explain": "finalize",
}

ROUTES: dict[str, Callable[[AgentState], str]] = {
    "ingest": lambda state: "finalize" if state.get("halt") else "pii",
    "guardrail": lambda state: (
        "finalize"
        if state.get("halt")
        else ("plan" if state.get("retry_plan") else "explain")
    ),
}


class AgentGraph:
    """Bounded deterministic executor over the same nodes LangGraph compiles."""

    def __init__(self, ctx: AgentContext) -> None:
        self.ctx = ctx

    def run(self, request: AgentRequest, max_steps: int = 20) -> AgentState:
        state: AgentState = {
            "request": request,
            "errors": [],
            "warnings": [],
            "halt": False,
            "retry_plan": False,
            "repair_count": 0,
            "trace": [],
        }
        current = "ingest"
        for _ in range(max_steps):
            node = NODES[current]
            with self.ctx.carbon_tracker.track("agent_node", current, request.run_id):
                try:
                    state = node(state, self.ctx)
                except Exception as exc:
                    state.setdefault("errors", []).append(f"{current} failed: {type(exc).__name__}: {exc}")
                    state["halt"] = True
            state.setdefault("trace", []).append(current)
            if current == "finalize":
                break
            current = (
                "finalize"
                if state.get("halt")
                else (ROUTES[current](state) if current in ROUTES else FLOW[current])
            )
        else:  # pragma: no cover - defensive loop bound
            state.setdefault("errors", []).append("agent exceeded maximum step budget")
            state["halt"] = True
        return state


def build_langgraph(ctx: AgentContext) -> Any:
    """Compile the production LangGraph state machine (requires `langgraph`)."""
    from langgraph.graph import END, StateGraph  # type: ignore[import-not-found]

    builder: Any = StateGraph(AgentState)
    for name, node in NODES.items():
        builder.add_node(name, lambda state, fn=node: fn(state, ctx))
    builder.set_entry_point("ingest")
    for source, target in FLOW.items():
        if source in ROUTES:
            options = {"ingest": ("pii", "finalize"), "guardrail": ("plan", "explain", "finalize")}[source]
            builder.add_conditional_edges(source, ROUTES[source], {option: option for option in options})
        else:
            builder.add_edge(source, target)
    builder.add_edge("finalize", END)
    return builder.compile()


__all__ = [
    "GOOGLE_FLOW",
    "GOOGLE_NODES",
    "GOOGLE_ROUTES",
    "AgentContext",
    "AgentGraph",
    "AgentRequest",
    "AgentState",
    "GoogleWorkflowContext",
    "GoogleWorkflowExecutor",
    "NODES",
    "build_google_langgraph",
    "build_langgraph",
    "cognitive_load_node",
    "human_validation_node",
    "input_node",
    "llm_decision_node",
    "pii_scrubbing_node",
    "telemetry_node",
    "tool_execution_node",
]
