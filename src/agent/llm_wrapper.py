"""Resilient local LLM wrapper with native tool calling and strict JSON validation.

Design guarantees
-----------------
* The wrapper accepts only a :class:`ScrubbedInput`; raw user text cannot be passed in.
* Ollama ``/api/chat`` and OpenAI-compatible vLLM ``/v1/chat/completions`` tool calls are
  supported. If the provider returns plain JSON, it is parsed and validated too.
* Every model-produced string is scrubbed again before it is returned to the workflow.
* Malformed syntax or schema violations trigger a bounded self-correction retry.
* ``auto`` mode degrades to the deterministic rules planner when the local model is down;
  explicitly selected providers fail closed with :class:`LLMOutputError` (HTTP 503).
"""

from __future__ import annotations

import json
from typing import Any, TypeVar, cast

import httpx
from pydantic import Field, TypeAdapter, ValidationError

from src.agent.llm import LLMOutputError
from src.agent.state import RiskLevel, ScrubbedInput, ToolBinding, ToolName
from src.config import Settings, get_settings
from src.domain import StrictModel
from src.governance.pii_scrubber import PIIGate, PIILeakError, PIIScrubber
from src.observability import get_logger, log_event
from src.telemetry.carbon_tracker import CarbonTracker

logger = get_logger(__name__)
T = TypeVar("T", bound=StrictModel)


class ToolSpec(StrictModel):
    name: ToolName
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class LLMDecision(StrictModel):
    rationale: str
    bindings: list[ToolBinding] = Field(default_factory=list)
    provider: str = "rules"


HIGH_RISK_TOOLS = frozenset({ToolName.CALENDAR_RESCHEDULE})


class ResilientLLM:
    """Strict, privacy-gated tool-selection client for Ollama/vLLM."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        scrubber: PIIScrubber | None = None,
        pii_gate: PIIGate | None = None,
        carbon_tracker: CarbonTracker | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.scrubber = scrubber or PIIScrubber(self.settings)
        self.pii_gate = pii_gate or PIIGate(self.scrubber)
        self.carbon = carbon_tracker or CarbonTracker(self.settings)
        self._client = client

    # -- generic strict JSON completion ----------------------------------------

    async def complete_json(
        self,
        model_type: type[T],
        system: str,
        scrubbed_user: ScrubbedInput,
        *,
        retries: int | None = None,
        run_id: str = "llm",
    ) -> T:
        """Complete a strict Pydantic model with self-correction on validation failure."""
        if not scrubbed_user.safe:
            raise PIILeakError("unscrubbed text reached the LLM wrapper")
        adapter: TypeAdapter[T] = TypeAdapter(model_type)
        schema = adapter.json_schema()
        attempts = (self.settings.llm_max_json_retries if retries is None else retries) + 1
        prompt = (
            f"{system}\n\nReturn ONLY JSON matching this schema:\n{json.dumps(schema)}\n\n"
            f"Scrubbed request:\n{scrubbed_user.text}"
        )
        last_error = "no response"
        for attempt in range(attempts):
            correction = (
                f"\nPrevious output failed validation: {last_error}\nReturn corrected JSON only." if attempt else ""
            )
            try:
                raw = await self._generate(prompt + correction, schema, run_id)
                return adapter.validate_python(raw)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = str(exc)[:800]
                log_event(logger, "llm.schema_retry", level=30, run_id=run_id, attempt=attempt + 1)
        raise LLMOutputError(f"LLM failed schema validation after {attempts} attempts: {last_error}")

    # -- native tool-calling decision ------------------------------------------

    async def decide(
        self,
        scrubbed: ScrubbedInput,
        *,
        available_tools: list[ToolSpec],
        load_score: float | None,
        run_id: str,
        hints: list[ToolName] | None = None,
    ) -> LLMDecision:
        """Select zero or more allowed tools from scrubbed context only."""
        if not scrubbed.safe:
            raise PIILeakError("unscrubbed message reached LLM decision")
        with self.carbon.track("llm_decision", "llm_decision", run_id):
            if self.settings.llm_mode == "rules":
                return self._rules_decision(scrubbed, available_tools, hints or [], load_score)

            allowed = {spec.name: spec for spec in available_tools}
            tool_payload = [
                {
                    "type": "function",
                    "function": {
                        "name": spec.name.value,
                        "description": spec.description,
                        "parameters": spec.parameters or {"type": "object", "properties": {}},
                    },
                }
                for spec in available_tools
            ]
            system = (
                "You are Smart Work-Life AI. Choose only from the provided tools. "
                "Never ask for raw names, emails or identifiers. Use the pseudonymised context only. "
                "Calendar rescheduling is high risk and must not be chosen without explicit confirmation. "
                "Return rationales in the user's language."
            )
            user = f"{scrubbed.text}\nCognitive load score: {load_score if load_score is not None else 'unknown'}"
            attempts = self.settings.llm_max_json_retries + 1
            last_error = "no response"
            for attempt in range(attempts):
                correction = f"Previous decision was invalid: {last_error}. Correct it." if attempt else ""
                try:
                    raw = await self._chat(
                        system=system,
                        user=user + correction,
                        tools=tool_payload,
                        run_id=run_id,
                    )
                    decision = self._parse_decision(raw, allowed)
                    return self._scrub_decision(decision)
                except (LLMOutputError, json.JSONDecodeError, ValidationError, ValueError) as exc:
                    last_error = str(exc)[:800]
                    log_event(logger, "llm.tool_retry", level=30, run_id=run_id, attempt=attempt + 1)

            if self.settings.llm_mode == "auto":
                log_event(logger, "llm.auto_fallback", level=30, run_id=run_id, error=last_error)
                return self._rules_decision(scrubbed, available_tools, hints or [], load_score)
            raise LLMOutputError(f"LLM tool decision failed after {attempts} attempts: {last_error}")

    # -- provider transport -----------------------------------------------------

    def _provider(self) -> str:
        configured = self.settings.llm_provider
        if configured != "auto":
            return configured
        return "vllm" if self.settings.vllm_url else "ollama"

    async def _post(self, url: str, payload: dict[str, Any], run_id: str) -> dict[str, Any]:
        try:
            if self._client is not None:
                response = await self._client.post(url, json=payload)
            else:
                async with httpx.AsyncClient(timeout=self.settings.llm_timeout_s) as client:
                    response = await client.post(url, json=payload)
            response.raise_for_status()
            data: Any = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMOutputError(f"LLM provider unavailable at {url}: {exc}") from exc
        if not isinstance(data, dict):
            raise LLMOutputError("LLM provider returned a non-object payload")
        log_event(logger, "llm.response", run_id=run_id, provider=self._provider(), url=url)
        return data

    async def _generate(self, prompt: str, schema: dict[str, Any], run_id: str) -> Any:
        provider = self._provider()
        options = {"temperature": self.settings.llm_temperature, "seed": 42, "num_predict": 1024}
        if provider == "vllm":
            url = f"{self.settings.vllm_url.rstrip('/')}/v1/completions"
            payload = {
                "model": self.settings.vllm_model,
                "prompt": prompt,
                "max_tokens": 1024,
                "temperature": self.settings.llm_temperature,
            }
            data = await self._post(url, payload, run_id)
            choices = data.get("choices") or []
            text = choices[0].get("text", "") if choices else ""
        else:
            url = f"{self.settings.ollama_url.rstrip('/')}/api/generate"
            payload = {
                "model": self.settings.ollama_model,
                "prompt": prompt,
                "format": schema,
                "stream": False,
                "options": options,
            }
            data = await self._post(url, payload, run_id)
            text = data.get("response", "")
        if not isinstance(text, str) or not text.strip():
            raise LLMOutputError("LLM returned an empty completion")
        return json.loads(text)

    async def _chat(
        self,
        *,
        system: str,
        user: str,
        tools: list[dict[str, Any]],
        run_id: str,
    ) -> dict[str, Any]:
        provider = self._provider()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if provider == "vllm":
            url = f"{self.settings.vllm_url.rstrip('/')}/v1/chat/completions"
            payload = {
                "model": self.settings.vllm_model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": self.settings.llm_temperature,
            }
        else:
            url = f"{self.settings.ollama_url.rstrip('/')}/api/chat"
            payload = {
                "model": self.settings.ollama_model,
                "messages": messages,
                "tools": tools,
                "stream": False,
                "format": "json",
                "options": {"temperature": self.settings.llm_temperature, "seed": 42},
            }
        data = await self._post(url, payload, run_id)  # type: ignore[arg-type]
        if provider == "vllm":
            choices = data.get("choices") or []
            message = choices[0].get("message", {}) if choices else {}
        else:
            message = data.get("message") or {}
        if not isinstance(message, dict):
            raise LLMOutputError("LLM chat message was not an object")
        return message

    # -- parsing / validation ---------------------------------------------------

    @staticmethod
    def _arguments(raw: Any) -> dict[str, Any]:
        if raw is None:
            return {}
        if isinstance(raw, str):
            raw = json.loads(raw)
        if not isinstance(raw, dict):
            raise ValueError("tool arguments must be a JSON object")
        return cast(dict[str, Any], raw)

    def _parse_decision(
        self,
        message: dict[str, Any],
        allowed: dict[ToolName, ToolSpec],
    ) -> LLMDecision:
        calls: list[dict[str, Any]] = []
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                raise ValueError("malformed tool call")
            function = call.get("function") or call
            if not isinstance(function, dict):
                raise ValueError("malformed tool function")
            calls.append(
                {
                    "name": function.get("name"),
                    "arguments": self._arguments(function.get("arguments")),
                    "rationale": str(function.get("rationale") or message.get("content") or ""),
                }
            )
        if not calls:
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                return LLMDecision(rationale="No tool required.", bindings=[], provider=self._provider())
            raw = json.loads(content)
            if not isinstance(raw, dict):
                raise ValueError("LLM content must be a JSON object")
            if "bindings" in raw:
                items = raw.get("bindings") or []
            elif "tool" in raw:
                items = [{"name": raw["tool"], "arguments": raw.get("arguments") or {}, "rationale": raw.get("rationale", "")}]
            else:
                items = []
            for item in items:
                if not isinstance(item, dict):
                    raise ValueError("malformed binding")
                calls.append(
                    {
                        "name": item.get("name"),
                        "arguments": self._arguments(item.get("arguments")),
                        "rationale": str(item.get("rationale") or raw.get("rationale", "")),
                    }
                )
        bindings: list[ToolBinding] = []
        for call in calls:
            try:
                name = ToolName(str(call["name"]))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"LLM selected an unknown tool: {call.get('name')!r}") from exc
            if name not in allowed:
                raise ValueError(f"LLM selected a tool that is not enabled: {name.value}")
            rationale, _ = self._scrub_text(str(call.get("rationale") or ""))
            bindings.append(
                ToolBinding(
                    name=name,
                    arguments=call["arguments"],
                    rationale=rationale,
                    risk=RiskLevel.HIGH if name in HIGH_RISK_TOOLS else RiskLevel.LOW,
                    requires_confirmation=name in HIGH_RISK_TOOLS,
                )
            )
        rationale, _ = self._scrub_text(str(message.get("content") or "Tool selection completed."))
        return LLMDecision(rationale=rationale[:512], bindings=bindings, provider=self._provider())

    def _scrub_text(self, text: str) -> tuple[str, int]:
        result = self.scrubber.scrub_text(text)
        if not result.safe:
            raise PIILeakError("LLM output failed PII verification")
        self.pii_gate.assert_clean(result)
        return result.text, len(result.detections)

    def _scrub_decision(self, decision: LLMDecision) -> LLMDecision:
        rationale, _ = self._scrub_text(decision.rationale)
        cleaned: list[ToolBinding] = []
        for binding in decision.bindings:
            args = dict(binding.arguments)
            for key, value in list(args.items()):
                if isinstance(value, str):
                    args[key], _ = self._scrub_text(value)
            binding_rationale, _ = self._scrub_text(binding.rationale)
            cleaned.append(binding.model_copy(update={"arguments": args, "rationale": binding_rationale}))
        return decision.model_copy(update={"rationale": rationale[:512], "bindings": cleaned})

    # -- deterministic fallback -------------------------------------------------

    @staticmethod
    def _rules_decision(
        scrubbed: ScrubbedInput,
        available_tools: list[ToolSpec],
        hints: list[ToolName],
        load_score: float | None,
    ) -> LLMDecision:
        allowed = {spec.name for spec in available_tools}
        text = scrubbed.text.lower()
        selected: list[ToolName] = []
        for hint in hints:
            if hint in allowed and hint not in selected:
                selected.append(hint)
        if not selected:
            if any(word in text for word in ("reschedule", "déplacer", "deplacer", "move", "retarder")):
                selected.append(ToolName.CALENDAR_RESCHEDULE)
            if any(word in text for word in ("deep work", "focus", "concent", "protection")):
                selected.append(ToolName.CALENDAR_CREATE_FOCUS_BLOCK)
            if any(word in text for word in ("rest", "repos", "pause")):
                selected.append(ToolName.CALENDAR_CREATE_FOCUS_BLOCK)
            if any(word in text for word in ("log", "sheets", "sheet", "tableur", "carbone", "co2", "charge")):
                selected.append(ToolName.SHEETS_LOG_COGNITIVE_LOAD)
        selected = [name for name in selected if name in allowed]
        if not selected and ToolName.CALENDAR_GET_EVENTS in allowed:
            selected.append(ToolName.CALENDAR_GET_EVENTS)
        bindings = [
            ToolBinding(
                name=name,
                arguments={},
                rationale=f"Règle déterministe: outil autorisé sélectionné (charge={load_score}).",
                risk=RiskLevel.HIGH if name in HIGH_RISK_TOOLS else RiskLevel.LOW,
                requires_confirmation=name in HIGH_RISK_TOOLS,
            )
            for name in selected
        ]
        return LLMDecision(
            rationale=f"Plan de repli déterministe (scrubber={scrubbed.scrubber_version}).",
            bindings=bindings,
            provider="rules",
        )


__all__ = ["HIGH_RISK_TOOLS", "LLMDecision", "ResilientLLM", "ToolSpec"]
