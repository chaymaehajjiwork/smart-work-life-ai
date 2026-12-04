"""Central, environment-driven configuration.

All runtime knobs live here so that governance settings (PII secret, energy model,
guardrail thresholds) cannot be accidentally bypassed by individual modules.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Validated application settings (SWL_ environment prefix)."""

    model_config = SettingsConfigDict(
        env_prefix="SWL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    environment: str = Field(default="development", pattern="^(development|staging|production)$")
    log_level: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
    pii_secret: SecretStr = Field(default=SecretStr("dev-only-insecure-pii-key"))
    ner_backend: str = Field(default="auto", pattern="^(auto|spacy|heuristic)$")
    ner_model: str = "fr_core_news_md"

    vector_backend: str = Field(default="local", pattern="^(local|qdrant)$")
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "worklife_policies"
    embedding_backend: str = Field(default="hashing", pattern="^(hashing|ollama|sentence_transformers)$")
    embedding_dim: int = Field(default=384, ge=32, le=4096)
    embedding_model: str = "nomic-embed-text"

    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b-instruct-q4_K_M"
    vllm_url: str = "http://localhost:8001"
    vllm_model: str = "llama3.1:8b-instruct-q4_K_M"
    llm_timeout_s: float = Field(default=30.0, gt=0)
    llm_temperature: float = Field(default=0.0, ge=0, le=0)
    llm_mode: str = Field(default="auto", pattern="^(auto|ollama|rules)$")
    llm_provider: str = Field(default="auto", pattern="^(auto|ollama|vllm)$")
    llm_max_json_retries: int = Field(default=2, ge=0, le=5)

    # Official Google API integration. All write paths are disabled until both
    # the deployment-level consent flag and the per-call consent argument are true.
    credentials_dir: str = f"{_PROJECT_ROOT / 'credentials'}"
    google_client_secret_path: str = f"{_PROJECT_ROOT / 'credentials' / 'client_secret.json'}"
    google_token_path: str = f"{_PROJECT_ROOT / 'credentials' / 'token.json'}"
    google_oauth_redirect_port: int = 8765
    google_calendar_id: str = "primary"
    google_sheet_id: str = ""
    google_sheet_log_range: str = "CognitiveLoad!A1:F1"
    google_sheet_wellbeing_range: str = "Wellbeing!A1:H1"
    google_sheet_assistant_tasks_range: str = "AssistantTasks!A1:H1"
    google_scopes: str = (
        "https://www.googleapis.com/auth/calendar.events,"
        "https://www.googleapis.com/auth/spreadsheets"
    )
    google_calendar_write_consent: bool = False
    google_sheets_write_consent: bool = False
    google_deep_work_consent: bool = False
    google_rest_window_consent: bool = False
    google_require_explicit_confirmation: bool = True
    google_max_retries: int = Field(default=4, ge=0, le=10)
    google_retry_base_delay_s: float = Field(default=0.5, gt=0, le=30)
    google_retry_max_delay_s: float = Field(default=8.0, gt=0, le=60)
    google_request_timeout_s: float = Field(default=20.0, gt=0, le=120)

    audit_path: str = f"{_PROJECT_ROOT / 'data' / 'audit.jsonl'}"
    workflow_state_path: str = f"{_PROJECT_ROOT / 'data' / 'workflow_state.jsonl'}"

    assistant_data_path: str = f"{_PROJECT_ROOT / 'data' / 'assistant.json'}"

    # One-input UI → Google sync. Operator opt-in is the deployment gate; the explicit
    # "Organiser" click is recorded as the per-request consent for each write batch.
    ui_google_sync: bool = False

    feature_db: str = f"sqlite:///{_PROJECT_ROOT / 'data' / 'features.db'}"
    lineage_sink: str = Field(default="jsonl", pattern="^(jsonl|http)$")
    lineage_path: str = f"{_PROJECT_ROOT / 'data' / 'lineage.jsonl'}"
    lineage_http_url: str = "http://localhost:5000/lineage"
    lineage_namespace: str = "smart-worklife"

    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment: str = "smart-worklife-optimization"

    carbon_grid_intensity_g_per_kwh: float = Field(default=380.0, ge=0)
    carbon_tdp_w: float = Field(default=65.0, gt=0)
    carbon_provider: str = Field(default="auto", pattern="^(auto|codecarbon|cpu_model)$")

    rate_limit_capacity: int = Field(default=60, ge=1)
    rate_limit_refill_per_s: float = Field(default=0.5, gt=0)
    cors_origins: str = "http://localhost:3000,http://localhost:8080"

    max_daily_work_hours: float = Field(default=8.0, gt=0, le=24)
    min_break_minutes: int = Field(default=15, ge=0, le=180)
    max_consecutive_meeting_minutes: int = Field(default=120, ge=30, le=480)
    max_plan_iterations: int = Field(default=3, ge=1, le=20)

    @field_validator("ollama_model", mode="before")
    @classmethod
    def _accept_legacy_model_name(cls, value: Any) -> Any:
        legacy = os.getenv("SWL_OLLM_MODEL")
        return legacy or value

    def pii_key(self) -> bytes:
        """Return the HMAC key used for irreversible PII tokenisation."""
        return self.pii_secret.get_secret_value().encode("utf-8")

    @property
    def google_scope_list(self) -> list[str]:
        return [scope.strip() for scope in self.google_scopes.split(",") if scope.strip()]

    @property
    def client_secret_file(self) -> Path:
        return Path(self.google_client_secret_path)

    @property
    def token_file(self) -> Path:
        return Path(self.google_token_path)

    def confirmation_token(self, payload: str) -> str:
        """Issue a deterministic HMAC challenge for a human validation decision."""
        return hmac.new(self.pii_key(), f"confirm:{payload}".encode("utf-8"), hashlib.sha256).hexdigest()[:24]

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def guardrail_fingerprint(self) -> str:
        """Stable fingerprint of the active policy, recorded in lineage facets."""
        payload = (
            f"{self.max_daily_work_hours}|{self.min_break_minutes}|"
            f"{self.max_consecutive_meeting_minutes}|{self.environment}"
        )
        return hmac.new(self.pii_key(), payload.encode(), hashlib.sha256).hexdigest()[:16]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()  # type: ignore[call-arg]
    if settings.environment == "production":
        if settings.pii_secret.get_secret_value().startswith("dev-only"):
            raise RuntimeError("SWL_PII_SECRET must be set to a strong secret in production")
        if settings.ner_backend == "heuristic":
            # Heuristic NER is allowed as a fallback, but production must opt in explicitly.
            pass
    return settings


def reset_settings_cache() -> None:
    """Testing/startup helper; safe to call before re-reading env variables."""
    get_settings.cache_clear()


def env_file_path() -> Path:
    """Resolve the writable .env file (``SWL_ENV_FILE`` overrides the default)."""

    override = os.getenv("SWL_ENV_FILE", "").strip()
    return Path(override) if override else _PROJECT_ROOT / ".env"


def update_env_file(values: dict[str, str], path: Path | None = None) -> None:
    """Upsert plain key/value pairs without reordering or dropping existing lines."""

    target = path or env_file_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = target.read_text(encoding="utf-8").splitlines() if target.exists() else []
    updated: list[str] = []
    seen: set[str] = set()
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in values:
                updated.append(f"{key}={values[key]}")
                seen.add(key)
                continue
        updated.append(line)
    for key, value in values.items():
        if key not in seen:
            updated.append(f"{key}={value}")
    target.write_text("\n".join(updated).rstrip() + "\n", encoding="utf-8")
