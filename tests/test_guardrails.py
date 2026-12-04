"""Security and governance regression tests: privacy gate, tool allow-list, guardrails."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from src.agent import llm as llm_module
from src.agent.graph import AgentContext, AgentGraph, AgentRequest
from src.agent.llm import LLMOutputError, OllamaJSONClient, PlanDraft
from src.agent.tools import CalendarOptimizer, ToolRegistry, validate_plan
from src.config import Settings
from src.domain import Constraints, OptimizationPlan, TimeWindow
from src.governance.pii_scrubber import PIIGate, PIILeakError, PIIScrubber, ScrubResult, assert_no_pii

from tests.conftest import REFERENCE, make_behaviors, make_event


def test_pii_gate_fails_closed_on_raw_and_residual_payloads(settings: Settings) -> None:
    gate = PIIGate(PIIScrubber(settings))
    result = ScrubResult(text="raw@example.com", original_sha256="x", detections=[], safe=False)
    with pytest.raises(PIILeakError):
        gate.assert_clean(result)
    with pytest.raises(PIILeakError):
        gate.assert_clean("raw text")  # type: ignore[arg-type]
    good = gate.scrubber.scrub_text("Contact raw@example.com")
    gate.assert_clean(good)


def test_tokenisation_cannot_reveal_original_value(settings: Settings) -> None:
    scrubber = PIIScrubber(settings)
    raw = "marie.curie@institut.fr"
    token = scrubber.scrub_text(raw).text
    assert raw not in token
    assert "institut" not in token
    assert token.startswith("[PII_EMAIL_")


def test_product_names_are_not_tokenized_as_people(settings: Settings) -> None:
    scrubber = PIIScrubber(settings)
    result = scrubber.scrub_text("Créer un Google Sheet pour Marie Curie à 14h")
    assert "Google Sheet" in result.text
    assert "[PII_PERSON_" in result.text
    assert "Marie Curie" not in result.text


def test_tool_registry_denies_unknown_and_dangerous_tools(settings: Settings) -> None:
    registry = ToolRegistry()
    for tool in ("system.exec", "pii.reveal", "db.raw_query", "does.not.exist"):
        result = registry.invoke(tool, {})
        assert not result.success
        assert result.errors
    assert [spec["name"] for spec in registry.specs()] == ["calendar.optimize"]


def test_tool_rejects_unscrubbed_events(settings: Settings) -> None:
    registry = ToolRegistry()
    raw_event = make_event("raw", "secret@company.com sync", REFERENCE + timedelta(hours=1))
    result = registry.invoke(
        "calendar.optimize",
        {
            "events": [raw_event],
            "constraints": Constraints.from_settings(settings).model_dump(mode="json"),
            "reference_time": REFERENCE,
        },
    )
    assert not result.success
    assert "ScrubbedEvent" in result.errors[0] or "PII" in result.errors[0]


def test_policy_guardrails_are_hard_constraints(settings: Settings) -> None:
    scrubber = PIIScrubber(settings)
    constraints = Constraints.from_settings(settings)
    protected_start = (REFERENCE + timedelta(hours=3)).time()
    protected_end = (REFERENCE + timedelta(hours=4)).time()
    constraints.protected_windows.append(TimeWindow(start=protected_start, end=protected_end, label="lunch"))
    events = [
        scrubber.scrub_event(make_event("m1", "Long workshop", REFERENCE + timedelta(hours=1), 180, priority=1)),
        scrubber.scrub_event(make_event("m2", "Optional call", REFERENCE + timedelta(hours=1), 120, priority=5)),
    ]
    plan = CalendarOptimizer().optimize(events, constraints, REFERENCE)
    assert not validate_plan(plan, constraints, REFERENCE.date())
    for event in plan.events:
        assert event.start.time() >= constraints.earliest_start
        assert event.end.time() <= constraints.latest_end
        assert not (protected_start <= event.start.time() < protected_end)


def test_guardrail_detects_invalid_plan(settings: Settings) -> None:
    constraints = Constraints.from_settings(settings)
    start = REFERENCE + timedelta(hours=1)
    bad_plan = OptimizationPlan(
        events=[make_event("bad", "Meeting", start, 300)],
        actions=[],
        feasible=True,
        violations_resolved=0,
    )
    assert any("guardrails" in message for message in validate_plan(bad_plan, constraints, REFERENCE.date()))


def test_llm_json_output_is_schema_validated(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    class FakeAsyncClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def post(self, *args: object, **kwargs: object) -> httpx.Response:
            payload = {
                "title": "Rebalance",
                "rationale": "Reduce meeting load",
                "actions": [],
                "confidence": 0.9,
                "unexpected_field": "must be rejected",
            }
            return httpx.Response(
                200,
                json={"response": json.dumps(payload)},
                request=httpx.Request("POST", "http://ollama.local/api/generate"),
            )

    monkeypatch.setattr(llm_module.httpx, "AsyncClient", FakeAsyncClient)
    client = OllamaJSONClient(settings)
    with pytest.raises(LLMOutputError):
        asyncio.run(client.complete_json(PlanDraft, "system", "user", retries=0))

    with pytest.raises(ValueError):
        PlanDraft.model_validate({"title": "x", "rationale": "y", "actions": [{"action_type": "exec", "event_id": "1", "reason": "r"}]})


def test_agent_never_passes_raw_pii_to_recommendation(settings: Settings) -> None:
    ctx = AgentContext.build(settings)
    raw_events = [
        make_event("p1", "Review with Jean Dupont jean.dupont@corp.fr", REFERENCE + timedelta(hours=1), 120),
        make_event("p2", "Deep work", REFERENCE + timedelta(hours=5), 120, "focus"),
    ]
    state = AgentGraph(ctx).run(
        AgentRequest(
            run_id="guardrail-run",
            reference_time=REFERENCE + timedelta(hours=8),
            events=raw_events,
            behaviors=make_behaviors(),
            constraints=Constraints.from_settings(settings),
        )
    )
    assert not state.get("errors"), state.get("errors")
    recommendation = state["recommendation"]
    assert "jean.dupont@corp.fr" not in json.dumps(recommendation.model_dump(mode="json"))
    assert recommendation.guardrails_passed
    assert recommendation.factors
    factors_json = json.dumps(recommendation.model_dump(mode="json")["factors"]).lower()
    assert "consecutive" in factors_json or "meeting" in factors_json
    assert_no_pii(recommendation.explanation)
