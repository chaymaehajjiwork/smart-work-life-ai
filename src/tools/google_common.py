"""Shared OAuth2, retry and tool-registration utilities for Google API tools.

Optional third-party imports are intentionally lazy: the rest of the application (and
the full offline test suite) must work when Google libraries are not installed. When they
are installed, the real ``google-api-python-client`` / ``google-auth-oauthlib`` code path
is used. Tests inject a fake service object, so no live credentials are ever required.
"""

from __future__ import annotations

import asyncio
import random
import socket
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol, runtime_checkable

from src.config import Settings, get_settings
from src.observability import get_logger, log_event

logger = get_logger(__name__)

try:  # LangChain's decorator is used when installed; tests run without it.
    from langchain_core.tools import tool as _langchain_tool  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - depends on optional dependency

    def _langchain_tool(*args: Any, **kwargs: Any) -> Any:
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn


tool = _langchain_tool


class GoogleToolError(RuntimeError):
    """Base class for recoverable Google tool failures."""


class GoogleConfigurationError(GoogleToolError):
    """Credentials, consent or identifiers are missing/misconfigured."""


class ConfirmationRequiredError(GoogleToolError):
    """A high-risk action was attempted without a valid HMAC confirmation token."""


class ConsentDeniedError(GoogleToolError):
    """Deployment or request-level consent was not granted."""


RETRYABLE_STATUS_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})


def _status_code(exc: BaseException) -> int | None:
    response = getattr(exc, "resp", None) or getattr(exc, "response", None)
    status = getattr(response, "status_code", None) or getattr(response, "status", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return None


def is_retryable(exc: BaseException) -> bool:
    """Rate limits, transient HTTP failures and socket timeouts are retryable."""
    status = _status_code(exc)
    if status in RETRYABLE_STATUS_CODES:
        return True
    return isinstance(exc, (TimeoutError, socket.timeout, ConnectionError, asyncio.TimeoutError))


def backoff_delay(settings: Settings, attempt: int) -> float:
    """Exponential backoff with bounded jitter (attempt is zero-based)."""
    raw = settings.google_retry_base_delay_s * (2**attempt)
    bounded = min(settings.google_retry_max_delay_s, raw)
    return round(bounded * (0.75 + 0.25 * random.random()), 4)


def retry_sync(
    operation: Callable[[], Any],
    *,
    settings: Settings,
    tool_name: str,
    run_id: str,
) -> Any:
    """Execute a blocking Google API request with bounded exponential backoff."""
    attempts = settings.google_max_retries + 1
    for attempt in range(attempts):
        try:
            return operation()
        except Exception as exc:
            if not is_retryable(exc) or attempt == attempts - 1:
                log_event(
                    logger,
                    "google.tool_failed",
                    level=40 if not is_retryable(exc) else 30,
                    tool=tool_name,
                    run_id=run_id,
                    attempt=attempt + 1,
                    error_type=type(exc).__name__,
                    status=_status_code(exc),
                    retryable=is_retryable(exc),
                )
                raise GoogleToolError(f"{tool_name} failed after {attempt + 1} attempt(s): {exc}") from exc
            delay = backoff_delay(settings, attempt)
            log_event(
                logger,
                "google.tool_retry",
                level=30,
                tool=tool_name,
                run_id=run_id,
                attempt=attempt + 1,
                delay_s=delay,
                error_type=type(exc).__name__,
                status=_status_code(exc),
            )
            time.sleep(delay)
    raise GoogleToolError(f"{tool_name} exhausted retries")  # pragma: no cover - loop always returns/raises


async def retry_async(
    operation: Callable[[], Any],
    *,
    settings: Settings,
    tool_name: str,
    run_id: str,
) -> Any:
    """Non-blocking wrapper around :func:`retry_sync` for FastAPI handlers."""
    return await asyncio.to_thread(retry_sync, operation, settings=settings, tool_name=tool_name, run_id=run_id)


@runtime_checkable
class CredentialsProvider(Protocol):
    def credentials(self) -> Any: ...


class GoogleCredentialsProvider:
    """Loads/refreshes OAuth2 credentials from disk, then starts consent flow if needed.

    ``token.json`` is refreshed in place with restrictive permissions. The client secret
    is read only from the configured path (never from source code or API payloads).
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def _imports(self) -> tuple[Any, Any, Any]:
        try:
            from google.auth.transport.requests import Request  # type: ignore[import-not-found]
            from google.oauth2.credentials import Credentials  # type: ignore[import-not-found]
            from google_auth_oauthlib.flow import InstalledAppFlow  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise GoogleConfigurationError(
                "Install google-api-python-client and google-auth-oauthlib to use Google tools"
            ) from exc
        return Credentials, Request, InstalledAppFlow

    def credentials(self) -> Any:
        Credentials, Request, InstalledAppFlow = self._imports()
        scopes = self.settings.google_scope_list
        token_path: Path = self.settings.token_file
        secret_path: Path = self.settings.client_secret_file
        creds: Any | None = None

        if token_path.exists():
            try:
                creds = Credentials.from_authorized_user_file(str(token_path), scopes)
            except Exception as exc:
                log_event(logger, "google.token_invalid", level=30, error=str(exc))
                creds = None

        if creds is not None and creds.valid:
            return creds

        if creds is not None and getattr(creds, "expired", False) and getattr(creds, "refresh_token", None):
            try:
                creds.refresh(Request())
                self._persist(creds, token_path)
                return creds
            except Exception as exc:
                log_event(logger, "google.token_refresh_failed", level=30, error=str(exc))

        if not secret_path.exists():
            raise GoogleConfigurationError(
                f"Google OAuth client secret not found at {secret_path}. "
                "Configure credentials/client_secret.json (see README)."
            )
        try:
            flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), scopes)
            creds = flow.run_local_server(
                port=self.settings.google_oauth_redirect_port,
                prompt="consent",
                access_type="offline",
            )
        except Exception as exc:
            raise GoogleConfigurationError(f"OAuth consent flow failed: {exc}") from exc
        self._persist(creds, token_path)
        return creds

    @staticmethod
    def _persist(creds: Any, token_path: Path) -> None:
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")
        try:  # POSIX only; Windows ignores chmod silently.
            token_path.chmod(0o600)
        except OSError:  # pragma: no cover - platform dependent
            pass

    def build_service(self, api: str, version: str) -> Any:
        try:
            from googleapiclient.discovery import build  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise GoogleConfigurationError(
                "Install google-api-python-client to use Google tools"
            ) from exc
        return build(
            api,
            version,
            credentials=self.credentials(),
            cache_discovery=False,
        )


def parse_rfc3339(value: str) -> Any:  # returns datetime but Any keeps imports lazy-friendly
    """Parse Google RFC3339 timestamps including a trailing ``Z``."""
    from datetime import datetime

    normalized = value.replace("Z", "+00:00") if value.endswith("Z") else value
    return datetime.fromisoformat(normalized)


__all__ = [
    "ConfirmationRequiredError",
    "ConsentDeniedError",
    "CredentialsProvider",
    "GoogleConfigurationError",
    "GoogleCredentialsProvider",
    "GoogleToolError",
    "backoff_delay",
    "is_retryable",
    "parse_rfc3339",
    "retry_async",
    "retry_sync",
    "tool",
]
