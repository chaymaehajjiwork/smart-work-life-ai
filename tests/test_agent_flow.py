"""Governed agent-flow tests: tool binding, retries, consent gates and persistence.

All Google and LLM boundaries are mocked; no credentials, network or Ollama server is
needed. The tests assert the privacy and human-validation invariants end to end.
"""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from src.agent.google_workflow import GoogleWorkflowContext, GoogleWorkflowExecutor
from src.agent.llm import LLMOutputError, PlanDraft
from src.agent.llm_wrapper import LLMDecision, ResilientLLM, ToolSpec
from src.agent.state import (
    AgentWorkflowState,
    InMemoryStateStore,
    JsonlStateStore,
    RiskLevel,
    ScrubbedInput,
    ToolBinding,
    ToolName,
    WorkflowConsent,
    WorkflowRequest,
    WorkflowStatus,
)
from src.config import Settings
from src.governance.audit_logger import AuditLogger, canonical_digest
from src.governance.pii_scrubber import PIIGate, PIIScrubber
from src.telemetry.carbon_tracker import CarbonTracker
from src.tools.calendar_tools import (
    CalendarTools,
    RescheduleEventInput,
    reschedule_confirmation_token,
)
from tests.conftest import REFERENCE, make_behaviors, make_event
from tests.test_calendar_tools import FakeCalendarService

RAW_MESSAGE = "Déplacer la réunion de Jean Dupont jean.dupont@corp.fr vers 14h"
NEW_START = REFERENCE + timedelta(hours=6)


class FakeResponse:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._data


class FakeAsyncClient:
    def __init__(self, *responses: dict[str, Any]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def post(self, url: str, json: dict[str, Any]) -> FakeResponse:
        self.calls.append((url, json))
        return FakeResponse(self.responses.pop(0))


class FakeDecisionLLM:
    def __init__(self, decision: LLMDecision) -> None:
        self.decision = decision
        self.scrubbed_inputs: list[str] = []

    async def decide(
        self,
        scrubbed: ScrubbedInput,
        *,
        available_tools: list[ToolSpec],
        load_score: float | None,
        run_id: str,
        hints: list[ToolName] | None = None,
    ) -> LLMDecision:
        self.scrubbed_inputs.append(scrubbed.text)
        self.available_tools = available_tools
        return self.decision


def _scrubbed(text: str) -> ScrubbedInput:
    return ScrubbedInput(
        text=text,
        original_sha256=canonical_digest(text),
        safe=True,
        scrubber_version="test-scrubber",
    )


def _specs() -> list[ToolSpec]:
    return [
        ToolSpec(
            name=ToolName.CALENDAR_GET_EVENTS,
            description="Read PII-scrubbed calendar events.",
            parameters={"type": "object", "properties": {}},
        ),
        ToolSpec(
            name=ToolName.CALENDAR_RESCHEDULE,
            description="Move an event after explicit confirmation.",
            parameters={"type": "object", "properties": {}},
        ),
    ]


def _reschedule_decision() -> LLMDecision:
    return LLMDecision(
        rationale="Déplacement proposé après validation humaine.",
        bindings=[
            ToolBinding(
                name=ToolName.CALENDAR_RESCHEDULE,
                arguments={"event_id": "evt-move", "new_start": NEW_START.isoformat()},
                rationale="Créneau libre identifié.",
                risk=RiskLevel.HIGH,
                requires_confirmation=True,
            )
        ],
        provider="test",
    )


def _request(tokens: dict[ToolName, str] | None = None, run_id: str = "flow-move") -> WorkflowRequest:
    return WorkflowRequest(
        run_id=run_id,
        message=RAW_MESSAGE,
        reference_time=REFERENCE,
        entity_id="user-pseudonym-42",
        consent=WorkflowConsent(calendar_read=True, calendar_write=True),
        confirmation_tokens=tokens or {},
        behaviors=make_behaviors(),
        events=[make_event("evt-move", "Weekly sync", REFERENCE + timedelta(hours=7))],
    )


def _context(
    settings: Settings,
    tmp_path: Path,
    decision: LLMDecision,
    service: FakeCalendarService | None = None,
    store: InMemoryStateStore | None = None,
) -> GoogleWorkflowContext:
    scrubber = PIIScrubber(settings)
    gate = PIIGate(scrubber)
    audit = AuditLogger(path=tmp_path / "flow-audit.jsonl", settings=settings)
    carbon = CarbonTracker(settings)
    fake_service = service or FakeCalendarService()
    fake_service.events_resource.get_result = {
        "id": "evt-move",
        "summary": "Weekly sync",
        "start": {"dateTime": "2026-11-27T15:00:00"},
        "end": {"dateTime": "2026-11-27T16:00:00"},
    }
    return GoogleWorkflowContext.build(
        settings,
        scrubber=scrubber,
        pii_gate=gate,
        audit=audit,
        carbon=carbon,
        state_store=store or InMemoryStateStore(),
        calendar=CalendarTools(
            settings,
            service=fake_service,
            scrubber=scrubber,
            pii_gate=gate,
            audit=audit,
            carbon_tracker=carbon,
        ),
        llm=FakeDecisionLLM(decision),
    )


def test_native_ollama_tool_calls_are_parsed_and_re_scrubbed(settings: Settings) -> None:
    client = FakeAsyncClient(
        {
            "message": {
                "content": "Outil sélectionné.",
                "tool_calls": [
                    {
                        "function": {
                            "name": "calendar.reschedule_event",
                            "arguments": json.dumps(
                                {"event_id": "evt-1", "new_start": "2026-11-27T14:00:00+00:00"}
                            ),
                            "rationale": "Déplacement demandé par jean.dupont@corp.fr",
                        }
                    }
                ],
            }
        }
    )
    llm = ResilientLLM(
        settings.model_copy(update={"llm_mode": "ollama", "llm_provider": "ollama"}),
        scrubber=PIIScrubber(settings),
        client=client,  # type: ignore[arg-type]
    )

    decision = asyncio.run(
        llm.decide(
            _scrubbed("Déplacer la réunion de [PII_EMAIL_abc] à 14h"),
            available_tools=_specs(),
            load_score=55.0,
            run_id="native-tools",
        )
    )

    assert len(decision.bindings) == 1
    binding = decision.bindings[0]
    assert binding.name == ToolName.CALENDAR_RESCHEDULE
    assert binding.arguments["event_id"] == "evt-1"
    assert binding.risk == RiskLevel.HIGH and binding.requires_confirmation
    assert "jean.dupont@corp.fr" not in binding.rationale
    assert "jean.dupont@corp.fr" not in decision.rationale
    assert client.calls[0][0].endswith("/api/chat")
    names = [tool["function"]["name"] for tool in client.calls[0][1]["tools"]]
    assert names == ["calendar.get_events", "calendar.reschedule_event"]


def test_invalid_tool_call_self_corrects_on_retry(settings: Settings) -> None:
    client = FakeAsyncClient(
        {
            "message": {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "calendar.delete_event", "arguments": "{}", "rationale": "bad"}}
                ],
            }
        },
        {
            "message": {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "calendar.get_events", "arguments": "{}", "rationale": "corrected"}}
                ],
            }
        },
    )
    llm = ResilientLLM(
        settings.model_copy(
            update={"llm_mode": "ollama", "llm_provider": "ollama", "llm_max_json_retries": 1}
        ),
        scrubber=PIIScrubber(settings),
        client=client,  # type: ignore[arg-type]
    )

    decision = asyncio.run(
        llm.decide(
            _scrubbed("Quel est mon agenda ?"),
            available_tools=_specs(),
            load_score=None,
            run_id="retry-tools",
        )
    )

    assert [binding.name for binding in decision.bindings] == [ToolName.CALENDAR_GET_EVENTS]
    assert len(client.calls) == 2
    assert "Previous decision was invalid" in client.calls[1][1]["messages"][-1]["content"]


def test_strict_json_completion_retries_on_schema_violation(settings: Settings) -> None:
    client = FakeAsyncClient(
        {"response": json.dumps({"title": "incomplet"})},
        {
            "response": json.dumps(
                {"title": "Plan valide", "rationale": "Schéma respecté.", "actions": [], "confidence": 0.4}
            )
        },
    )
    llm = ResilientLLM(
        settings.model_copy(update={"llm_provider": "ollama"}),
        scrubber=PIIScrubber(settings),
        client=client,  # type: ignore[arg-type]
    )

    draft = asyncio.run(
        llm.complete_json(
            PlanDraft,
            "Planifie.",
            _scrubbed("Charge élevée, prévoir une pause."),
            retries=1,
            run_id="retry-json",
        )
    )

    assert draft.title == "Plan valide"
    assert len(client.calls) == 2
    assert "Previous output failed validation" in client.calls[1][1]["prompt"]


def test_auto_mode_falls_back_to_rules_but_forced_provider_fails_closed(settings: Settings) -> None:
    def _llm(mode: str) -> ResilientLLM:
        return ResilientLLM(
            settings.model_copy(
                update={"llm_mode": mode, "llm_provider": "ollama", "llm_max_json_retries": 0}
            ),
            scrubber=PIIScrubber(settings),
            client=FakeAsyncClient({"message": {"content": "not json at all"}}),  # type: ignore[arg-type]
        )

    fallback = asyncio.run(
        _llm("auto").decide(
            _scrubbed("Je veux logger ma charge cognitive."),
            available_tools=_specs()
            + [
                ToolSpec(
                    name=ToolName.SHEETS_LOG_COGNITIVE_LOAD,
                    description="Log cognitive load.",
                    parameters={"type": "object", "properties": {}},
                )
            ],
            load_score=70.0,
            run_id="auto-fallback",
            hints=[ToolName.SHEETS_LOG_COGNITIVE_LOAD],
        )
    )
    assert fallback.provider == "rules"
    assert [binding.name for binding in fallback.bindings] == [ToolName.SHEETS_LOG_COGNITIVE_LOAD]

    with pytest.raises(LLMOutputError):
        asyncio.run(
            _llm("ollama").decide(
                _scrubbed("Je veux logger ma charge cognitive."),
                available_tools=_specs(),
                load_score=70.0,
                run_id="forced-ollama",
            )
        )


def test_human_validation_gate_blocks_reschedule_until_confirmed(
    settings: Settings, tmp_path: Path
) -> None:
    writable = settings.model_copy(
        update={
            "google_calendar_write_consent": True,
            "google_require_explicit_confirmation": True,
        }
    )
    service = FakeCalendarService()
    store = InMemoryStateStore()
    ctx = _context(writable, tmp_path, _reschedule_decision(), service=service, store=store)
    executor = GoogleWorkflowExecutor(ctx)

    pending = asyncio.run(executor.run(_request()))

    assert pending.status == WorkflowStatus.AWAITING_CONFIRMATION
    assert pending.validation.approved is False
    assert pending.validation.required_confirmations == [ToolName.CALENDAR_RESCHEDULE]
    assert ToolName.CALENDAR_RESCHEDULE.value in pending.confirmation_challenges
    assert not [name for name, _ in service.events_resource.calls if name == "patch"]
    assert ctx.audit.verify_chain()
    assert store.load("flow-move") is not None

    token = reschedule_confirmation_token(
        RescheduleEventInput(run_id="flow-move", event_id="evt-move", new_start=NEW_START),
        writable,
    )
    approved = asyncio.run(executor.run(_request(tokens={ToolName.CALENDAR_RESCHEDULE: token})))

    assert approved.status == WorkflowStatus.COMPLETED
    assert approved.validation.approved is True
    assert len(approved.results) == 1
    assert approved.results[0].success is True
    assert approved.telemetry.carbon_gco2eq >= 0.0
    patches = [kwargs for name, kwargs in service.events_resource.calls if name == "patch"]
    assert len(patches) == 1
    assert patches[0]["body"]["start"]["dateTime"] == NEW_START.isoformat()
    assert "Jean Dupont" not in ctx.llm.scrubbed_inputs[0]  # type: ignore[attr-defined]


def test_persisted_state_and_audit_never_contain_raw_user_text(
    settings: Settings, tmp_path: Path
) -> None:
    writable = settings.model_copy(
        update={"google_calendar_write_consent": True, "google_require_explicit_confirmation": True}
    )
    state_path = tmp_path / "workflow.jsonl"
    store = JsonlStateStore(state_path)
    ctx = _context(writable, tmp_path, _reschedule_decision(), store=store)

    state = asyncio.run(GoogleWorkflowExecutor(ctx).run(_request()))

    dumped = state.model_dump(mode="json")
    assert state.input_sha256 == canonical_digest(RAW_MESSAGE)
    assert state.scrubbed is not None and state.scrubbed.safe
    assert "Jean Dupont" not in state.scrubbed.text
    assert "jean.dupont@corp.fr" not in state.scrubbed.text
    assert "Jean Dupont" not in json.dumps(dumped, ensure_ascii=False)
    assert "jean.dupont@corp.fr" not in state_path.read_text(encoding="utf-8")
    assert "Jean Dupont" not in (tmp_path / "flow-audit.jsonl").read_text(encoding="utf-8")
    assert store.load(state.run_id) is not None
    assert store.load(state.run_id) == state

    updated = state.model_copy(update={"status": WorkflowStatus.FAILED})
    store.save(updated)
    assert store.load(state.run_id).status == WorkflowStatus.FAILED  # type: ignore[union-attr]


def test_tool_allowlist_never_exposes_destructive_actions(settings: Settings, tmp_path: Path) -> None:
    assert not any(word in name.value for name in ToolName for word in ("delete", "cancel", "remove"))

    ctx = _context(settings, tmp_path, LLMDecision(rationale=""))
    no_consent = _request(run_id="no-consent").model_copy(update={"consent": WorkflowConsent()})
    assert ctx.tool_specs(no_consent) == []

    read_only = _request(run_id="read-only").model_copy(
        update={"consent": WorkflowConsent(calendar_read=True)}
    )
    assert [spec.name for spec in ctx.tool_specs(read_only)] == [ToolName.CALENDAR_GET_EVENTS]

    writable = settings.model_copy(
        update={
            "google_calendar_write_consent": True,
            "google_sheets_write_consent": True,
        }
    )
    ctx.settings = writable
    full_consent = _request(run_id="full").model_copy(
        update={
            "consent": WorkflowConsent(
                calendar_read=True, calendar_write=True, sheets_write=True, deep_work=True, rest_window=True
            )
        }
    )
    names = {spec.name for spec in ctx.tool_specs(full_consent)}
    assert names == {
        ToolName.CALENDAR_GET_EVENTS,
        ToolName.CALENDAR_RESCHEDULE,
        ToolName.CALENDAR_CREATE_FOCUS_BLOCK,
        ToolName.SHEETS_LOG_COGNITIVE_LOAD,
        ToolName.SHEETS_APPEND_WELLBEING,
    }
