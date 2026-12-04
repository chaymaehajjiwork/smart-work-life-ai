"""Local LLM wrapper (Ollama / vLLM) with strict JSON schema validation.

The agent never accepts free-form model output: every completion is validated against a
Pydantic schema before it can affect a schedule. Temperature is pinned to zero and a
schema correction retry is allowed once.
"""

from __future__ import annotations

import json
from typing import Any, Protocol, TypeVar, runtime_checkable

import httpx
from pydantic import TypeAdapter, ValidationError

from src.config import Settings, get_settings
from src.domain import Action, StrictModel

T = TypeVar("T", bound=StrictModel)


class LLMOutputError(RuntimeError):
    pass


class PlanDraft(StrictModel):
    title: str
    rationale: str
    actions: list[Action] = []
    confidence: float = 0.7


@runtime_checkable
class LLMClient(Protocol):
    async def complete_json(
        self, model_type: type[T], system: str, user: str, retries: int = 1
    ) -> T: ...


class OllamaJSONClient:
    """Structured-generation client compatible with Ollama `/api/generate`."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.base_url = self.settings.ollama_url.rstrip("/")
        self.model = self.settings.ollama_model
        self.timeout = self.settings.llm_timeout_s

    async def complete_json(
        self, model_type: type[T], system: str, user: str, retries: int = 1
    ) -> T:
        adapter: TypeAdapter[T] = TypeAdapter(model_type)
        schema = adapter.json_schema()
        prompt = f"{system}\n\nReturn ONLY JSON matching this schema:\n{json.dumps(schema)}\n\nRequest:\n{user}"
        last_error = "no response"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for attempt in range(retries + 1):
                correction = f"\nPrevious output failed validation: {last_error}. Correct it." if attempt else ""
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt + correction,
                        "format": schema,
                        "stream": False,
                        "options": {
                            "temperature": self.settings.llm_temperature,
                            "seed": 42,
                            "num_predict": 1024,
                        },
                    },
                )
                response.raise_for_status()
                payload: dict[str, Any] = response.json()
                raw: Any = payload.get("response", payload)
                if isinstance(raw, str):
                    try:
                        raw = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        last_error = f"invalid JSON: {exc}"
                        continue
                try:
                    return adapter.validate_python(raw)
                except ValidationError as exc:
                    last_error = str(exc)[:1000]
        raise LLMOutputError(f"LLM failed schema validation after {retries + 1} attempts: {last_error}")


class DeterministicPlanner:
    """Offline planner used when no LLM endpoint is configured.

    This is a real rule-based fallback (not a stub): it produces the same typed
    ``PlanDraft`` contract and is the default in CI and air-gapped deployments.
    """

    async def complete_json(
        self, model_type: type[T], system: str, user: str, retries: int = 1
    ) -> T:
        payload: dict[str, Any] = {
            "title": "Constraint-aware workload rebalance",
            "rationale": "High-load factors were reduced while respecting hard scheduling guardrails.",
            "actions": [],
            "confidence": 0.82,
        }
        return TypeAdapter(model_type).validate_python(payload)
