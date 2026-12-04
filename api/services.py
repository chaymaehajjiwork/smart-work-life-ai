"""Application services shared by the REST endpoints and the multi-tool agent.

The console does not bypass any governance gate: every tool either reuses the same
ingest/optimise pipelines as the REST API or calls a scrubber-gated service directly.
Tool choice is deterministic and auditable; an LLM can be added behind the router without
changing the tool contracts.
"""

from __future__ import annotations

import re
import time
import unicodedata
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from api.errors import OptimizationError, PipelineValidationError
from api.schemas import (
    AgentContextData,
    AgentInvokeRequest,
    AgentInvokeResponse,
    AgentToolCall,
    CarbonSummary,
    IngestRequest,
    IngestResponse,
    OptimizationRequest,
    OptimizationResponse,
)
from src.agent.graph import AgentRequest
from src.domain import CarbonRecord, Constraints, ScheduleEvent
from src.governance.pii_scrubber import PIILeakError, assert_no_pii
from src.governance.quality import default_behavior_suite, default_schedule_suite
from src.ml.feature_store import CognitiveLoadScorer, FeatureVectorEngine
from src.vector.chunker import RecursiveChunker, ScrubbedDocument


# ---------------------------------------------------------------------------
# Core pipelines (also used verbatim by /v1/ingest and /v1/optimize)
# ---------------------------------------------------------------------------


def run_ingest(ctx: Any, payload: IngestRequest) -> IngestResponse:
    tracker = ctx.services.carbon_tracker
    run_id = f"ingest-{uuid.uuid4()}"
    with tracker.track("http_ingest", "api", run_id):
        scrubbed = ctx.scrubber.scrub_events(payload.events)
        ctx.pii_gate.assert_clean(scrubbed)
        schedule_report = ctx.quality.validate(
            [event.model_dump(mode="json") for event in payload.events],
            default_schedule_suite(),
            "api.schedule",
        )
        behavior_report = ctx.quality.validate(
            [event.model_dump(mode="json") for event in payload.behaviors],
            default_behavior_suite(),
            "api.behavior",
        )
        if not (schedule_report.passed and behavior_report.passed):
            raise PipelineValidationError(
                "schedule=" + str(schedule_report.failed_checks)
                + " behavior=" + str(behavior_report.failed_checks)
            )

        documents: list[ScrubbedDocument] = []
        for item in scrubbed:
            text = " ".join(
                [item.event.title, item.event.description or "", item.event.location or "", *item.event.attendees]
            ).strip()
            documents.append(
                ScrubbedDocument(
                    doc_id=item.event.id,
                    text=text,
                    source=payload.source,
                    scrub_result=item.report.results["title"],
                    safe=item.safe,
                )
            )
        chunks: list[Any] = []
        for document in documents:
            chunks.extend(RecursiveChunker().chunk(document))
        vectors = ctx.services.embedding.embed([chunk.text for chunk in chunks]) if chunks else []
        indexed = ctx.services.vector_store.index_chunks(chunks, vectors) if chunks else 0

        score = None
        if scrubbed:
            reference = max(item.event.start for item in scrubbed)
            vector = FeatureVectorEngine().compute(
                [item.event for item in scrubbed],
                payload.behaviors,
                reference,
                Constraints.from_settings(ctx.settings),
            )
            score = CognitiveLoadScorer().score(vector, datetime.now(timezone.utc))
            if ctx.services.feature_store is not None:
                ctx.services.feature_store.write(payload.entity_id, reference, vector)

        lineage_event = ctx.lineage.record(
            transformer="api.ingest",
            version="0.1.0",
            source=payload.source,
            inputs=[f"stream://{payload.entity_id}"],
            outputs=["scrubbed://events", "vector://chunks", "feature://cognitive_load"],
            quality=schedule_report,
            run_id=run_id,
            metadata={
                "behavior_quality_passed": behavior_report.passed,
                "chunks_indexed": indexed,
                "load_score": score.load_score if score is not None else None,
            },
        )
    return IngestResponse(
        run_id=run_id,
        entity_id=payload.entity_id,
        accepted_events=len(scrubbed),
        accepted_behaviors=len(payload.behaviors),
        chunks_indexed=indexed,
        quality=schedule_report,
        carbon=CarbonSummary(**tracker.totals(run_id), backend=tracker.backend),
        lineage_event_id=lineage_event["run"]["runId"],
    )


def run_optimize(ctx: Any, payload: OptimizationRequest) -> OptimizationResponse:
    tracker = ctx.services.carbon_tracker
    run_id = f"opt-{uuid.uuid4()}"
    with tracker.track("http_optimize", "api", run_id):
        assert payload.reference_time is not None
        agent_request = AgentRequest.model_validate(
            {
                **payload.model_dump(exclude={"constraints"}),
                "constraints": (payload.constraints or Constraints.from_settings(ctx.settings)).model_dump(mode="json"),
                "run_id": run_id,
                "reference_time": payload.reference_time,
            }
        )
        state = ctx.graph.run(agent_request)
        if state.get("errors"):
            raise OptimizationError("; ".join(state["errors"]))
        recommendation = state["recommendation"]
    totals = tracker.totals(run_id)
    run_records = tracker.for_run(run_id)
    aggregate_carbon = CarbonRecord(
        operation="http_optimize",
        node="api",
        run_id=run_id,
        duration_s=totals["duration_s"],
        cpu_time_s=round(sum(record.cpu_time_s for record in run_records), 6),
        energy_kwh=totals["energy_kwh"],
        emissions_gco2eq=totals["emissions_gco2eq"],
        source=tracker.backend,  # type: ignore[arg-type]
        model=None if tracker.backend == "codecarbon" else f"cpu-{ctx.settings.carbon_tdp_w:.0f}W",
        recorded_at=datetime.now(timezone.utc),
    )
    lineage_event = ctx.lineage.record(
        transformer="api.optimize",
        version="0.1.0",
        source=payload.entity_id,
        inputs=["scrubbed://events", "vector://policies", "feature://cognitive_load"],
        outputs=[f"recommendation://{run_id}"],
        quality=state["quality"],
        run_id=run_id,
        metadata={
            "load_before": recommendation.before.load_score,
            "load_after": recommendation.after.load_score,
            "actions": len(recommendation.actions),
            "guardrails_passed": recommendation.guardrails_passed,
        },
        carbon=aggregate_carbon,
    )
    return OptimizationResponse(
        run_id=run_id,
        recommendation=recommendation,
        quality=state["quality"],
        retrieval_hits=len(state.get("retrieved", [])),
        carbon=CarbonSummary(**totals, backend=tracker.backend),
        lineage_event_id=lineage_event["run"]["runId"],
    )


# ---------------------------------------------------------------------------
# Agent tool layer
# ---------------------------------------------------------------------------

TOOL_DESCRIPTIONS: dict[str, str] = {
    "system.health": "État de l'API et des backends réellement actifs.",
    "system.capabilities": "Liste des outils accessibles à l'agent.",
    "schedule.optimize": "Optimise la charge cognitive du jour avec guardrails et XAI.",
    "knowledge.ingest": "Anonymise puis indexe un événement ou une politique dans le RAG.",
    "retrieval.search": "Recherche dans les chunks indexés (requête d'abord anonymisée).",
    "privacy.scrub": "Détecte et tokenise les PII avant tout traitement.",
    "quality.validate": "Exécute les expectations Great Expectations sur le contexte.",
    "governance.lineage": "Lit l'événement OpenLineage d'un run.",
    "greenops.carbon": "Agrège l'énergie et les émissions de la session.",
}

_SLASH_TOOLS: dict[str, str] = {
    "/health": "system.health",
    "/capabilities": "system.capabilities",
    "/optimize": "schedule.optimize",
    "/ingest": "knowledge.ingest",
    "/search": "retrieval.search",
    "/scrub": "privacy.scrub",
    "/quality": "quality.validate",
    "/lineage": "governance.lineage",
    "/carbon": "greenops.carbon",
}

_KEYWORDS: dict[str, tuple[str, ...]] = {
    "system.health": ("sante", "statut", "health", "backends", "capacites", "outils", "tools", "aide", "help"),
    "schedule.optimize": ("optimise", "optimize", "planifie", "agenda", "journee", "charge", "reorganise", "planning"),
    "knowledge.ingest": ("ingere", "ingest", "indexe", "memorise", "memoire", "document", "politique", "policy", "handbook", "regle"),
    "retrieval.search": ("cherche", "recherche", "search", "retrieve", "retrouve", "recupere", "trouve", "rag"),
    "privacy.scrub": ("pii", "anonymise", "scrub", "masque", "confidentialite", "rgpd", "privacy", "donnees personnelles"),
    "quality.validate": ("qualite", "quality", "validation", "valide", "expectations", "controle"),
    "governance.lineage": ("lignage", "lineage", "provenance", "tracabilite", "audit", "run id", "run_id"),
    "greenops.carbon": ("carbone", "carbon", "co2", "energie", "energy", "greenops", "empreinte"),
}

_TOOL_ORDER = list(TOOL_DESCRIPTIONS)


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode().split())


def _select_tools(message: str) -> list[str]:
    normalized = _normalize(message)
    explicit: list[str] = []
    for token in re.findall(r"/[a-z_]+", normalized):
        tool = _SLASH_TOOLS.get(token)
        if tool and tool not in explicit:
            explicit.append(tool)
    if explicit:
        return explicit[:4]

    scores = {
        tool: sum(1 for keyword in keywords if keyword in normalized)
        for tool, keywords in _KEYWORDS.items()
    }
    if scores.get("retrieval.search", 0):
        scores["knowledge.ingest"] = 0  # "chercher" is not "ingérer"
    ordered = sorted(
        (tool for tool, score in scores.items() if score > 0),
        key=lambda tool: (-scores[tool], _TOOL_ORDER.index(tool)),
    )
    return ordered[:4] or ["system.capabilities"]


def _argument_text(args: dict[str, Any]) -> str:
    context: AgentContextData = args["context"]
    if context.text:
        return context.text
    return re.sub(r"^/[a-z_]+\s*", "", args["message"]).strip() or args["message"]


def _tool_health(ctx: Any, _: dict[str, Any]) -> dict[str, Any]:
    from api.main import VERSION

    services = ctx.services
    return {
        "status": "ok",
        "version": VERSION,
        "environment": ctx.settings.environment,
        "vector_backend": type(services.vector_store).__name__,
        "carbon_backend": services.carbon_tracker.backend,
        "pii_backend": services.scrubber._ner.backend,
        "rate_limit_capacity": ctx.settings.rate_limit_capacity,
    }


def _tool_capabilities(ctx: Any, _: dict[str, Any]) -> dict[str, Any]:
    return {"tools": [{"name": name, "description": description} for name, description in TOOL_DESCRIPTIONS.items()]}


def _tool_scrub(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    text = _argument_text(args)
    result = ctx.scrubber.scrub_text(text)
    ctx.pii_gate.assert_clean(result)
    return {
        "safe": result.safe,
        "scrubbed_text": result.text,
        "kinds": sorted({detection.kind for detection in result.detections}),
        "detections": [
            {
                "kind": detection.kind,
                "detector": detection.detector,
                "confidence": detection.confidence,
                "token": detection.token,
            }
            for detection in result.detections
        ],
        "original_sha256": result.original_sha256[:12],
        "scrubber_version": result.scrubber_version,
    }


def _tool_quality(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    context: AgentContextData = args["context"]
    if not context.events:
        return {"passed": False, "note": "aucun événement dans le contexte", "checks": 0, "failed_checks": []}
    report = ctx.quality.validate(
        [event.model_dump(mode="json") for event in context.events],
        default_schedule_suite(),
        "agent.quality",
    )
    return {
        "passed": report.passed,
        "checks": len(report.checks),
        "failed_checks": report.failed_checks,
        "transformer_version": report.transformer_version,
    }


def _tool_ingest(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    context: AgentContextData = args["context"]
    events = list(context.events)
    if not events and context.text:
        start = context.reference_time or datetime.now(timezone.utc)
        events = [
            ScheduleEvent(
                id=f"agent-note-{uuid.uuid4().hex[:8]}",
                title=context.text[:512],
                start=start,
                end=start + timedelta(minutes=30),
                category="other",
                priority=3,
            )
        ]
    if not events and not context.behaviors:
        raise PipelineValidationError("fournissez un texte ou des événements à ingérer")
    result = run_ingest(
        ctx,
        IngestRequest(
            entity_id=context.entity_id,
            events=events,
            behaviors=context.behaviors,
            source="agent-console",
        ),
    )
    return {
        "run_id": result.run_id,
        "chunks_indexed": result.chunks_indexed,
        "quality_passed": result.quality.passed,
        "entity_id": result.entity_id,
    }


def _tool_search(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    query = ctx.scrubber.scrub_text(_argument_text(args))
    ctx.pii_gate.assert_clean(query)
    vector = ctx.services.embedding.embed([query.text])[0]
    hits = ctx.services.vector_store.search(query.text, vector, top_k=5)
    for hit in hits:
        if hit.metadata.get("pii_scrubbed") != "true":
            raise PIILeakError(f"retrieved unscrubbed chunk: {hit.id}")
    return {
        "query": query.text,
        "hits": [
            {
                "id": hit.id,
                "score": round(float(hit.score), 4),
                "text": hit.text[:400],
                "source": hit.metadata.get("source", "unknown"),
            }
            for hit in hits
        ],
    }


def _tool_optimize(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    context: AgentContextData = args["context"]
    if not context.events:
        raise PipelineValidationError("aucun événement dans le contexte : optimisation impossible")
    result = run_optimize(
        ctx,
        OptimizationRequest(
            entity_id=context.entity_id,
            events=context.events,
            behaviors=context.behaviors,
            reference_time=context.reference_time,
            constraints=context.constraints,
            language=args["language"],
        ),
    )
    recommendation = result.recommendation
    return {
        "run_id": result.run_id,
        "before": recommendation.before.load_score,
        "after": recommendation.after.load_score,
        "delta": round(recommendation.before.load_score - recommendation.after.load_score, 1),
        "severity_before": recommendation.before.severity,
        "severity_after": recommendation.after.severity,
        "actions": len(recommendation.actions),
        "top_actions": [
            {"type": action.action_type, "event_id": action.event_id, "reason": action.reason}
            for action in recommendation.actions[:3]
        ],
        "guardrails_passed": recommendation.guardrails_passed,
        "quality_passed": result.quality.passed,
        "retrieval_hits": result.retrieval_hits,
    }


def _tool_lineage(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    context: AgentContextData = args["context"]
    run_id = context.run_id or args.get("last_run_id")
    if not run_id:
        return {"found": False, "note": "aucun run_id fourni et aucun run précédent dans la session"}
    event = ctx.lineage.get(run_id)
    if event is None:
        return {"found": False, "run_id": run_id, "note": "run inconnu"}
    run_facets = event.get("run", {}).get("facets", {})
    transformer = run_facets.get("swl:transformer", {})
    return {
        "found": True,
        "run_id": run_id,
        "event_type": event.get("eventType"),
        "transformer": transformer.get("name"),
        "policy_fingerprint": transformer.get("policy_fingerprint"),
        "inputs": [dataset.get("name") for dataset in event.get("inputs", [])],
        "outputs": [dataset.get("name") for dataset in event.get("outputs", [])],
        "metadata": transformer.get("metadata", {}),
    }


def _tool_carbon(ctx: Any, _: dict[str, Any]) -> dict[str, Any]:
    tracker = ctx.services.carbon_tracker
    return {
        "backend": tracker.backend,
        "totals": tracker.totals(),
        "records": len(tracker.records),
        "recent": [
            {"operation": record.operation, "node": record.node, "emissions_gco2eq": record.emissions_gco2eq}
            for record in tracker.records[-3:]
        ],
    }


_TOOLS: dict[str, Any] = {
    "system.health": _tool_health,
    "system.capabilities": _tool_capabilities,
    "schedule.optimize": _tool_optimize,
    "knowledge.ingest": _tool_ingest,
    "retrieval.search": _tool_search,
    "privacy.scrub": _tool_scrub,
    "quality.validate": _tool_quality,
    "governance.lineage": _tool_lineage,
    "greenops.carbon": _tool_carbon,
}


def _synthesize(tool_calls: list[AgentToolCall], language: str) -> str:
    lines: list[str] = []
    for call in tool_calls:
        result = call.result
        if not call.success:
            lines.append(f"⚠ {call.tool} : {call.error}")
        elif call.tool == "system.capabilities":
            names = ", ".join(item["name"] for item in result.get("tools", []))
            lines.append(f"Outils disponibles : {names}.")
        elif call.tool == "system.health":
            lines.append(
                f"API {result['status']} · backend vecteur {result['vector_backend']} · "
                f"énergie {result['carbon_backend']} · PII {result['pii_backend']}."
            )
        elif call.tool == "schedule.optimize":
            lines.append(
                f"Charge {result['before']:.1f} → {result['after']:.1f} "
                f"(−{result['delta']:.1f} pts), {result['actions']} action(s), "
                f"guardrails {'respectés' if result['guardrails_passed'] else 'violés'}. Run {result['run_id']}."
            )
        elif call.tool == "privacy.scrub":
            lines.append(
                f"Anonymisation {'sûre' if result['safe'] else 'incomplète'} : "
                f"{len(result['detections'])} détection(s) · {', '.join(result['kinds']) or 'aucune catégorie'}."
            )
        elif call.tool == "retrieval.search":
            lines.append(f"Recherche RAG : {len(result['hits'])} chunk(s) récupéré(s) après scrubage.")
        elif call.tool == "knowledge.ingest":
            lines.append(
                f"Politique indexée : {result['chunks_indexed']} chunk(s), "
                f"qualité {'validée' if result['quality_passed'] else 'échouée'}."
            )
        elif call.tool == "quality.validate":
            lines.append(
                f"Qualité {'validée' if result['passed'] else 'échouée'} : "
                f"{result['checks']} contrôle(s), {len(result['failed_checks'])} échec(s)."
            )
        elif call.tool == "governance.lineage":
            lines.append(
                f"Lignage {result.get('transformer', 'inconnu')} · "
                f"{len(result.get('inputs', []))} entrée(s) → {len(result.get('outputs', []))} sortie(s)."
            )
        elif call.tool == "greenops.carbon":
            totals = result["totals"]
            lines.append(
                f"Empreinte session : {totals['energy_kwh']:.3e} kWh, "
                f"{totals['emissions_gco2eq']:.3e} g CO₂e ({result['backend']})."
            )
    suffix = "" if language == "fr" else " (EN)"
    return "\n\n".join(lines) + suffix if lines else "Aucun outil exécuté." + suffix


def invoke_agent(ctx: Any, payload: AgentInvokeRequest) -> AgentInvokeResponse:
    run_id = f"agent-{uuid.uuid4()}"
    context = payload.context or AgentContextData()
    tracker = ctx.services.carbon_tracker
    tool_calls: list[AgentToolCall] = []
    last_run_id = context.run_id

    with tracker.track("agent_invoke", "api", run_id):
        plan = _select_tools(payload.message)
        for tool in plan:
            started = time.perf_counter()
            success = True
            error: str | None = None
            try:
                result = _TOOLS[tool](
                    ctx,
                    {
                        "message": payload.message,
                        "context": context,
                        "language": payload.language,
                        "last_run_id": last_run_id,
                    },
                )
                if result.get("run_id"):
                    last_run_id = str(result["run_id"])
            except Exception as exc:
                success = False
                error = f"{type(exc).__name__}: {exc}"
                result = {"error": error}
            tool_calls.append(
                AgentToolCall(
                    tool=tool,
                    arguments={
                        "entity_id": context.entity_id,
                        "has_events": bool(context.events),
                        "has_text": bool(context.text),
                        "language": payload.language,
                    },
                    result=result,
                    duration_ms=round((time.perf_counter() - started) * 1000, 3),
                    success=success,
                    error=error,
                )
            )
        answer = _synthesize(tool_calls, payload.language)
        # Tokens are one-way pseudonyms, not PII; mask them with the same rule used by the scrubber.
        safe_answer = re.sub(r"\[PII_[A-Z_]+_[0-9a-f]{10}\]", " ", answer)
        assert_no_pii(safe_answer)

    lineage_event = ctx.lineage.record(
        transformer="api.agent_invoke",
        version="0.1.0",
        source=context.entity_id,
        inputs=["console://message", "context://session"],
        outputs=["agent://tool-results"],
        run_id=run_id,
        metadata={
            "tools": ",".join(plan),
            "succeeded": sum(1 for call in tool_calls if call.success),
            "failed": sum(1 for call in tool_calls if not call.success),
        },
    )
    return AgentInvokeResponse(
        run_id=run_id,
        message=payload.message,
        language=payload.language,
        plan=plan,
        answer=answer,
        tool_calls=tool_calls,
        carbon=CarbonSummary(**tracker.totals(run_id), backend=tracker.backend),
        lineage_event_id=lineage_event["run"]["runId"],
    )
