"""FastAPI production entrypoint.

Features: dependency-injected services, structured request logging with correlation IDs,
token-bucket rate limiting, explicit CORS allow-list, fail-closed error translation and
per-request energy accounting via CodeCarbon.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from api.assistant_service import (
    acknowledge_reminder,
    get_due_reminders,
    get_state,
    organize,
    set_task_status,
)
from api.errors import OptimizationError, PipelineValidationError
from api.schemas import (
    AgentInvokeRequest,
    AgentInvokeResponse,
    AssistantActionResponse,
    GoogleToolCallSummary,
    GoogleWorkflowRequest,
    GoogleWorkflowResponse,
    GoogleWorkflowStateResponse,
    AssistantDueResponse,
    AssistantOrganizeRequest,
    AssistantOrganizeResponse,
    AssistantStateResponse,
    AssistantTaskStatusRequest,
    CarbonResponse,
    ErrorResponse,
    GoogleConfigResponse,
    GoogleConfigUpdateRequest,
    GoogleConnectResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    LineageResponse,
    OptimizationRequest,
    OptimizationResponse,
)
from api.services import invoke_agent, run_ingest, run_optimize
from src.agent.google_workflow import GoogleWorkflowContext, GoogleWorkflowExecutor
from src.agent.graph import AgentContext, AgentGraph
from src.agent.llm import LLMOutputError
from src.assistant.planner import AssistantPlanner
from src.assistant.store import AssistantStore
from src.config import Settings, get_settings, update_env_file
from src.governance.audit_logger import AuditEvent, AuditLogger
from src.governance.data_lineage import LineageTracker
from src.governance.pii_scrubber import PIILeakError, PIIGate, PIIScrubber
from src.governance.quality import QualityValidator
from src.observability import bind_request_id, current_request_id, get_logger, log_event, new_request_id
from src.tools.calendar_tools import (
    CalendarEventsInput,
    CalendarEventsOutput,
    CalendarTools,
    FocusBlockInput,
    FocusBlockOutput,
    RescheduleEventInput,
    RescheduleEventOutput,
    configure_calendar_tools,
)
from src.tools.google_common import GoogleConfigurationError, GoogleToolError
from src.tools.sheets_tools import (
    CognitiveLoadLogInput,
    SheetsAppendOutput,
    SheetsTools,
    WellbeingMetricsInput,
    configure_sheets_tools,
)
from src.vector.chunker import RecursiveChunker

logger = get_logger(__name__)
VERSION = "0.1.0"
UI_DIR = Path(__file__).resolve().parents[1] / "web"


def _sheet_id_from_input(value: str) -> str:
    """Accept either a raw spreadsheet ID or a full Google Sheets URL."""

    raw = value.strip()
    if not raw:
        return ""
    match = re.search(r"/spreadsheets/d/([^/?#]+)", raw)
    if match:
        return unquote(match.group(1))
    if "docs.google.com" in raw or "sheets.google.com" in raw:
        raise ValueError("URL Google Sheets invalide : ID du tableur introuvable.")
    return raw


def _sheet_url(sheet_id: str) -> str | None:
    cleaned = sheet_id.strip()
    return f"https://docs.google.com/spreadsheets/d/{quote(cleaned, safe='')}/edit" if cleaned else None


def _google_config_payload(ctx: "AppContext", oauth: dict[str, Any]) -> GoogleConfigResponse:
    settings = ctx.settings
    sheet_id = settings.google_sheet_id.strip()
    secret_present = settings.client_secret_file.exists()
    token_present = settings.token_file.exists()
    write_consent = bool(
        settings.google_calendar_write_consent or settings.google_sheets_write_consent
    )
    return GoogleConfigResponse(
        sheet_id=sheet_id,
        calendar_id=settings.google_calendar_id.strip() or "primary",
        sheet_url=_sheet_url(sheet_id),
        client_secret_present=secret_present,
        token_present=token_present,
        ui_google_sync=bool(settings.ui_google_sync),
        write_consent=write_consent,
        calendar_write_consent=bool(settings.google_calendar_write_consent),
        sheets_write_consent=bool(settings.google_sheets_write_consent),
        oauth_in_progress=bool(oauth.get("in_progress")),
        oauth_error=oauth.get("error"),
        setup_complete=bool(
            sheet_id and secret_present and token_present and settings.ui_google_sync and write_consent
        ),
    )


@dataclass
class AppContext:
    settings: Settings
    services: AgentContext
    graph: AgentGraph
    scrubber: PIIScrubber
    pii_gate: PIIGate
    quality: QualityValidator
    lineage: LineageTracker
    chunker: RecursiveChunker
    assistant_store: AssistantStore
    assistant_planner: AssistantPlanner
    audit: AuditLogger
    google_workflow_ctx: GoogleWorkflowContext
    google_workflow: GoogleWorkflowExecutor


def _create_context(settings: Settings) -> AppContext:
    services = AgentContext.build(settings)
    audit = AuditLogger(settings=settings)
    google_ctx = GoogleWorkflowContext.build(settings, audit=audit, carbon_tracker=services.carbon_tracker)
    configure_calendar_tools(google_ctx.calendar)
    configure_sheets_tools(google_ctx.sheets)
    return AppContext(
        settings=settings,
        services=services,
        graph=AgentGraph(services),
        scrubber=services.scrubber,
        pii_gate=services.pii_gate,
        quality=services.quality_validator,
        lineage=LineageTracker(settings=settings),
        chunker=RecursiveChunker(),
        assistant_store=AssistantStore(settings.assistant_data_path),
        assistant_planner=AssistantPlanner(
            settings=settings, scrubber=services.scrubber, pii_gate=services.pii_gate
        ),
        audit=audit,
        google_workflow_ctx=google_ctx,
        google_workflow=GoogleWorkflowExecutor(google_ctx),
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        app.state.ctx = _create_context(resolved)
        log_event(logger, "api.startup", environment=resolved.environment, version=VERSION)
        yield
        store = app.state.ctx.services.feature_store
        if store is not None:
            store.engine.dispose()
        log_event(logger, "api.shutdown")

    app = FastAPI(
        title="Smart Work-Life AI",
        version=VERSION,
        description="Privacy-first, explainable workload optimisation agent",
        lifespan=lifespan,
        docs_url="/docs" if resolved.environment != "production" else None,
        redoc_url=None,
    )
    app.state.settings = resolved
    app.state.google_oauth: dict[str, Any] = {
        "in_progress": False,
        "error": None,
    }
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )
    if (UI_DIR / "assets").is_dir():
        app.mount("/ui/assets", StaticFiles(directory=UI_DIR / "assets"), name="ui-assets")

    buckets: dict[str, tuple[float, float]] = {}

    @app.middleware("http")
    async def rate_limit(request: Request, call_next: Any) -> Any:
        if (
            request.url.path in {
                "/",
                "/health",
                "/docs",
                "/openapi.json",
                "/v1/google/config",
            }
            or request.url.path.startswith("/ui")
        ):
            return await call_next(request)
        key = request.headers.get("x-api-key") or (request.client.host if request.client else "unknown")
        now = time.monotonic()
        tokens, updated = buckets.get(key, (float(resolved.rate_limit_capacity), now))
        tokens = min(float(resolved.rate_limit_capacity), tokens + (now - updated) * resolved.rate_limit_refill_per_s)
        if tokens < 1.0:
            buckets[key] = (tokens, now)
            retry_after = max(1, int((1.0 - tokens) / resolved.rate_limit_refill_per_s) + 1)
            return JSONResponse(
                status_code=429,
                content=ErrorResponse(
                    error={
                        "code": "RATE_LIMITED",
                        "message": "token bucket exhausted",
                        "request_id": current_request_id(),
                    }
                ).model_dump(mode="json"),
                headers={"Retry-After": str(retry_after)},
            )
        buckets[key] = (tokens - 1.0, now)
        return await call_next(request)

    @app.middleware("http")
    async def structured_logging(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("x-request-id") or new_request_id()
        bind_request_id(request_id)
        started = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        log_event(
            logger,
            "http.request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=round(duration_ms, 3),
        )
        return response

    def _error(code: str, message: str, status: int) -> JSONResponse:
        return JSONResponse(
            status_code=status,
            content=ErrorResponse(
                error={"code": code, "message": message[:1000], "request_id": current_request_id()}
            ).model_dump(mode="json"),
        )

    @app.exception_handler(PIILeakError)
    async def pii_error(_: Request, exc: PIILeakError) -> JSONResponse:
        log_event(logger, "security.pii_blocked", level=40, detail=str(exc))
        return _error("PII_BLOCKED", str(exc), 422)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _error("VALIDATION_ERROR", str(exc), 422)

    @app.exception_handler(PipelineValidationError)
    async def pipeline_error(_: Request, exc: PipelineValidationError) -> JSONResponse:
        return _error("DATA_QUALITY_FAILED", str(exc), 422)

    @app.exception_handler(OptimizationError)
    async def optimization_error(_: Request, exc: OptimizationError) -> JSONResponse:
        return _error("OPTIMIZATION_FAILED", str(exc), 422)

    @app.exception_handler(LLMOutputError)
    async def llm_error(_: Request, exc: LLMOutputError) -> JSONResponse:
        return _error("LLM_UNAVAILABLE", str(exc), 503)

    @app.exception_handler(GoogleConfigurationError)
    async def google_config_error(_: Request, exc: GoogleConfigurationError) -> JSONResponse:
        return _error("GOOGLE_NOT_CONFIGURED", str(exc), 503)

    @app.exception_handler(GoogleToolError)
    async def google_tool_error(_: Request, exc: GoogleToolError) -> JSONResponse:
        return _error("GOOGLE_TOOL_ERROR", str(exc), 502)

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        log_event(logger, "http.unhandled_exception", level=50, error=str(exc))
        return _error("INTERNAL_ERROR", "unexpected server error", 500)

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        ctx: AppContext = request.app.state.ctx
        services = ctx.services
        sheet_id = ctx.settings.google_sheet_id.strip()
        return HealthResponse(
            status="ok",
            version=VERSION,
            environment=ctx.settings.environment,
            vector_backend=type(services.vector_store).__name__,
            carbon_backend=services.carbon_tracker.backend,
            pii_ner_backend=services.scrubber._ner.backend,
            rate_limit_capacity=ctx.settings.rate_limit_capacity,
            llm_mode=ctx.settings.llm_mode,
            google_calendar_configured=ctx.settings.client_secret_file.exists(),
            google_sheets_configured=bool(sheet_id),
            google_sheet_url=_sheet_url(sheet_id),
            google_write_consent=bool(
                ctx.settings.google_calendar_write_consent or ctx.settings.google_sheets_write_consent
            ),
            ui_google_sync=ctx.settings.ui_google_sync,
        )

    # -- GUI-driven Google configuration ---------------------------------------

    @app.get("/v1/google/config", response_model=GoogleConfigResponse)
    async def google_config_state(request: Request) -> GoogleConfigResponse:
        ctx: AppContext = request.app.state.ctx
        return _google_config_payload(ctx, request.app.state.google_oauth)

    @app.post("/v1/google/config", response_model=GoogleConfigResponse)
    async def google_config_save(
        payload: GoogleConfigUpdateRequest, request: Request
    ) -> GoogleConfigResponse:
        ctx: AppContext = request.app.state.ctx
        settings = ctx.settings
        try:
            sheet_id = _sheet_id_from_input(payload.sheet_id)
        except ValueError as exc:
            return _error("VALIDATION_ERROR", str(exc), 422)

        if payload.client_secret_json is not None:
            try:
                secret = json.loads(payload.client_secret_json)
            except json.JSONDecodeError as exc:
                return _error("VALIDATION_ERROR", f"JSON client_secret invalide : {exc}", 422)
            if not isinstance(secret, dict) or not any(
                isinstance(secret.get(key), dict) and secret[key].get("client_id")
                for key in ("installed", "web")
            ):
                return _error(
                    "VALIDATION_ERROR",
                    "client_secret.json doit contenir une configuration OAuth 'installed' ou 'web'.",
                    422,
                )
            secret_path = settings.client_secret_file
            secret_path.parent.mkdir(parents=True, exist_ok=True)
            secret_path.write_text(payload.client_secret_json.strip(), encoding="utf-8")
            try:
                secret_path.chmod(0o600)
            except OSError:  # pragma: no cover - Windows ignores POSIX modes
                pass

        calendar_id = payload.calendar_id.strip() or "primary"
        settings.google_sheet_id = sheet_id
        settings.google_calendar_id = calendar_id
        settings.ui_google_sync = bool(payload.enable_sync)
        settings.google_calendar_write_consent = bool(payload.calendar_write_consent)
        settings.google_sheets_write_consent = bool(payload.sheets_write_consent)
        update_env_file(
            {
                "SWL_GOOGLE_SHEET_ID": sheet_id,
                "SWL_GOOGLE_CALENDAR_ID": calendar_id,
                "SWL_UI_GOOGLE_SYNC": str(settings.ui_google_sync).lower(),
                "SWL_GOOGLE_CALENDAR_WRITE_CONSENT": str(
                    settings.google_calendar_write_consent
                ).lower(),
                "SWL_GOOGLE_SHEETS_WRITE_CONSENT": str(
                    settings.google_sheets_write_consent
                ).lower(),
            }
        )
        ctx.google_workflow_ctx.invalidate()
        log_event(logger, "google.config_saved", sheet_configured=bool(sheet_id))
        return _google_config_payload(ctx, request.app.state.google_oauth)

    @app.post("/v1/google/connect", response_model=GoogleConnectResponse)
    async def google_connect(request: Request) -> GoogleConnectResponse:
        ctx: AppContext = request.app.state.ctx
        state: dict[str, Any] = request.app.state.google_oauth
        if state.get("in_progress"):
            return GoogleConnectResponse(
                started=False, status="already_running", message="Connexion Google déjà en cours."
            )
        if not ctx.settings.client_secret_file.exists():
            raise GoogleConfigurationError(
                "Colle d’abord le fichier client_secret.json dans la configuration Google."
            )
        if ctx.settings.token_file.exists():
            return GoogleConnectResponse(
                started=False, status="already_connected", message="Google est déjà connecté."
            )

        state["in_progress"] = True
        state["error"] = None

        def run_consent() -> None:
            try:
                ctx.google_workflow_ctx.connect_credentials()
                log_event(logger, "google.oauth_completed")
            except Exception as exc:  # the UI polls oauth_error for details
                state["error"] = str(exc)[:500]
                log_event(logger, "google.oauth_failed", level=40, error=str(exc)[:500])
            finally:
                state["in_progress"] = False
                ctx.google_workflow_ctx.invalidate()

        threading.Thread(target=run_consent, name="google-oauth", daemon=True).start()
        return GoogleConnectResponse(
            started=True,
            status="starting",
            message="La fenêtre Google va s’ouvrir ; valide le consentement une seule fois.",
        )

    @app.get("/ui", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(UI_DIR / "index.html")

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/ui", status_code=307)

    # -- Simple assistant: one input, LLM-planned sheet / agenda / alarms ----

    @app.post("/v1/assistant/organize", response_model=AssistantOrganizeResponse)
    async def assistant_organize(
        payload: AssistantOrganizeRequest, request: Request
    ) -> AssistantOrganizeResponse:
        return await organize(request.app.state.ctx, payload)

    @app.get("/v1/assistant/state", response_model=AssistantStateResponse)
    async def assistant_state(request: Request) -> AssistantStateResponse:
        return await asyncio.to_thread(get_state, request.app.state.ctx)

    @app.get("/v1/assistant/reminders/due", response_model=AssistantDueResponse)
    async def assistant_due(request: Request, window_minutes: int = 60) -> AssistantDueResponse:
        return await asyncio.to_thread(get_due_reminders, request.app.state.ctx, window_minutes)

    @app.post("/v1/assistant/tasks/{task_id}/status", response_model=AssistantActionResponse)
    async def assistant_task_status(
        task_id: str, payload: AssistantTaskStatusRequest, request: Request
    ) -> AssistantActionResponse:
        return await asyncio.to_thread(set_task_status, request.app.state.ctx, task_id, payload)

    @app.post("/v1/assistant/reminders/{reminder_id}/ack", response_model=AssistantActionResponse)
    async def assistant_reminder_ack(
        reminder_id: str, request: Request
    ) -> AssistantActionResponse:
        return await asyncio.to_thread(acknowledge_reminder, request.app.state.ctx, reminder_id)

    @app.post("/v1/ingest", response_model=IngestResponse)
    async def ingest(payload: IngestRequest, request: Request) -> IngestResponse:
        return await asyncio.to_thread(run_ingest, request.app.state.ctx, payload)

    @app.post("/v1/optimize", response_model=OptimizationResponse)
    async def optimize(payload: OptimizationRequest, request: Request) -> OptimizationResponse:
        return await asyncio.to_thread(run_optimize, request.app.state.ctx, payload)

    @app.post("/v1/agent/invoke", response_model=AgentInvokeResponse)
    async def agent_invoke(payload: AgentInvokeRequest, request: Request) -> AgentInvokeResponse:
        return await asyncio.to_thread(invoke_agent, request.app.state.ctx, payload)

    @app.get("/v1/metrics/carbon", response_model=CarbonResponse)
    async def carbon_metrics(request: Request) -> CarbonResponse:
        ctx: AppContext = request.app.state.ctx
        tracker = ctx.services.carbon_tracker
        return CarbonResponse(
            backend=tracker.backend,
            grid_intensity_g_per_kwh=ctx.settings.carbon_grid_intensity_g_per_kwh,
            totals=tracker.totals(),
            records=list(tracker.records),
        )

    @app.get("/v1/lineage/{run_id}", response_model=LineageResponse)
    async def lineage(run_id: str, request: Request) -> LineageResponse:
        ctx: AppContext = request.app.state.ctx
        event = ctx.lineage.get(run_id)
        if event is None:
            raise PipelineValidationError(f"unknown run_id: {run_id}")
        return LineageResponse(run_id=run_id, event=event)

    # -- Governed Google Calendar / Sheets agent -------------------------------

    @app.post("/v1/agent/google", response_model=GoogleWorkflowResponse)
    async def google_workflow_invoke(
        payload: GoogleWorkflowRequest, request: Request
    ) -> GoogleWorkflowResponse:
        ctx: AppContext = request.app.state.ctx
        state = await ctx.google_workflow.run(payload)
        return GoogleWorkflowResponse(
            run_id=state.run_id,
            status=state.status,
            phase=state.phase.value,
            answer=state.answer,
            pii_masked=state.scrubbed.pii_masked if state.scrubbed else 0,
            workload_score=state.load_assessment.load_score if state.load_assessment else None,
            bindings=[binding.name.value for binding in state.bindings],
            tool_calls=[
                GoogleToolCallSummary(
                    name=record.name,
                    success=record.success,
                    degraded=record.degraded,
                    warnings=record.warnings,
                    error=record.error,
                    carbon_gco2eq=record.carbon_gco2eq,
                )
                for record in state.results
            ],
            confirmation_challenges=state.confirmation_challenges,
            telemetry=state.telemetry,
            warnings=state.warnings,
            errors=state.errors,
            trace=[phase.value for phase in state.trace],
        )

    @app.get("/v1/agent/google/state/{run_id}", response_model=GoogleWorkflowStateResponse)
    async def google_workflow_state(run_id: str, request: Request) -> GoogleWorkflowStateResponse:
        ctx: AppContext = request.app.state.ctx
        state = ctx.google_workflow_ctx.state_store.load(run_id)
        if state is None:
            raise PipelineValidationError(f"unknown workflow run_id: {run_id}")
        return state

    @app.get("/v1/audit/{run_id}", response_model=list[AuditEvent])
    async def audit_trail(run_id: str, request: Request) -> list[AuditEvent]:
        ctx: AppContext = request.app.state.ctx
        return ctx.audit.read(run_id)

    # Direct tool endpoints (the simple UI never calls these).
    @app.post("/v1/google/calendar/events", response_model=CalendarEventsOutput)
    async def calendar_events(payload: CalendarEventsInput, request: Request) -> CalendarEventsOutput:
        ctx: AppContext = request.app.state.ctx
        return await ctx.google_workflow_ctx.calendar.get_events(payload)

    @app.post("/v1/google/calendar/reschedule", response_model=RescheduleEventOutput)
    async def calendar_reschedule(
        payload: RescheduleEventInput, request: Request
    ) -> RescheduleEventOutput:
        ctx: AppContext = request.app.state.ctx
        return await ctx.google_workflow_ctx.calendar.reschedule_event(payload)

    @app.post("/v1/google/calendar/focus-block", response_model=FocusBlockOutput)
    async def calendar_focus_block(
        payload: FocusBlockInput, request: Request
    ) -> FocusBlockOutput:
        ctx: AppContext = request.app.state.ctx
        return await ctx.google_workflow_ctx.calendar.create_focus_block(payload)

    @app.post("/v1/google/sheets/cognitive-load", response_model=SheetsAppendOutput)
    async def sheets_cognitive_load(
        payload: CognitiveLoadLogInput, request: Request
    ) -> SheetsAppendOutput:
        ctx: AppContext = request.app.state.ctx
        return await ctx.google_workflow_ctx.sheets.log_cognitive_load(payload)

    @app.post("/v1/google/sheets/wellbeing", response_model=SheetsAppendOutput)
    async def sheets_wellbeing(
        payload: WellbeingMetricsInput, request: Request
    ) -> SheetsAppendOutput:
        ctx: AppContext = request.app.state.ctx
        return await ctx.google_workflow_ctx.sheets.append_wellbeing_metrics(payload)

    return app


app = create_app()
