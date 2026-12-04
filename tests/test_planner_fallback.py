"""Guardrail tests: a schema-valid model refusal must never reach the user."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from src.assistant.models import AssistantPlan
from src.assistant.planner import AssistantPlanner
from src.config import Settings
from tests.conftest import REFERENCE


class RefusalLLM:
    async def complete_json(
        self,
        model_type: type[Any],
        system: str,
        user: str,
        retries: int = 1,
    ) -> AssistantPlan:
        return model_type(
            message=(
                "Je suis désolé, mais je ne peux pas créer un [PII_PERSON_187a66ece6] "
                "pour vous. Je suis un assistant virtuel."
            )
        )


def test_model_refusal_falls_back_to_deterministic_plan(settings: Settings) -> None:
    settings.llm_mode = "ollama"
    planner = AssistantPlanner(settings=settings, llm=RefusalLLM())

    result = planner.organize(
        "Finir le rapport à 14h pendant 90 min et me rappeler 15 min avant",
        REFERENCE,
        "fr",
    )

    assert result.mode == "rules"
    assert len(result.plan.tasks) == 1
    assert len(result.plan.calendar) == 1
    assert len(result.plan.reminders) == 1
    assert "désolé" not in result.plan.message.lower()
    assert "assistant virtuel" not in result.plan.message.lower()
    assert any("non exploitable" in warning for warning in result.warnings)


def test_dangling_task_references_are_repaired_without_losing_model_answer(settings: Settings) -> None:
    class DanglingLLM(RefusalLLM):
        async def complete_json(
            self,
            model_type: type[Any],
            system: str,
            user: str,
            retries: int = 1,
        ) -> AssistantPlan:
            return model_type(
                message="C'est fait.",
                tasks=[],
                calendar=[{"task_index": 0, "start_text": "14h", "duration_minutes": 90}],
                reminders=[{"task_index": 0, "minutes_before": 15}],
            )

    settings.llm_mode = "ollama"
    planner = AssistantPlanner(settings=settings, llm=DanglingLLM())
    result = planner.organize(
        "Finir le rapport à 14h pendant 90 min et me rappeler 15 min avant",
        REFERENCE,
        "fr",
    )

    assert result.mode == "ollama"
    assert result.plan.message == "C'est fait."
    assert len(result.plan.tasks) == 1
    assert result.plan.tasks[0].duration_minutes == 90
    assert len(result.plan.calendar) == 1
    assert len(result.plan.reminders) == 1
    assert any("complétées" in warning for warning in result.warnings)


def test_refusal_with_dangling_references_still_falls_back_to_rules(settings: Settings) -> None:
    class RefusingDanglingLLM(RefusalLLM):
        async def complete_json(
            self,
            model_type: type[Any],
            system: str,
            user: str,
            retries: int = 1,
        ) -> AssistantPlan:
            return model_type(
                message="Désolé, je ne peux pas.",
                calendar=[{"task_index": 0, "start_text": "14h"}],
                reminders=[{"task_index": 0, "minutes_before": 15}],
            )

    settings.llm_mode = "ollama"
    planner = AssistantPlanner(settings=settings, llm=RefusingDanglingLLM())
    result = planner.organize(
        "Finir le rapport à 14h pendant 90 min et me rappeler 15 min avant",
        REFERENCE,
        "fr",
    )

    assert result.mode == "rules"
    assert len(result.plan.tasks) == 1
    assert any("non exploitable" in warning for warning in result.warnings)


def test_model_refusal_is_replaced_even_when_tasks_are_present(settings: Settings) -> None:
    class PartialRefusalLLM(RefusalLLM):
        async def complete_json(
            self,
            model_type: type[Any],
            system: str,
            user: str,
            retries: int = 1,
        ) -> AssistantPlan:
            return model_type(
                message="Désolé, je ne peux pas aider.",
                tasks=[{"title": "Rapport", "duration_minutes": 30}],
            )

    settings.llm_mode = "ollama"
    planner = AssistantPlanner(settings=settings, llm=PartialRefusalLLM())
    result = planner.organize("Rapport", datetime(2026, 11, 27, 9, 0), "fr")

    assert len(result.plan.tasks) == 1
    assert "désolé" not in result.plan.message.lower()
    assert any("non exploitable" in warning for warning in result.warnings)
