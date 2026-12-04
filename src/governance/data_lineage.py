"""OpenLineage-compatible provenance tracking for every transformation.

Each ``record`` emits a complete OpenLineage v2 event including custom facets for:
source system, transformer version, quality status, policy fingerprint and carbon cost.
Sinks are append-only and replayable; JSONL is the offline default, HTTP targets an
OpenLineage-compatible collector in production.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx

from src.config import Settings, get_settings
from src.domain import CarbonRecord, QualityReport
from src.observability import get_logger, log_event

logger = get_logger(__name__)


class LineageError(RuntimeError):
    pass


@runtime_checkable
class LineageSink(Protocol):
    def emit(self, event: dict[str, Any]) -> None: ...

    def read(self, run_id: str) -> dict[str, Any] | None: ...


class JsonlLineageSink:
    """Append-only, fsync'd JSONL sink suitable for local audits and replay."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def emit(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, ensure_ascii=False, default=str)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                import os

                os.fsync(handle.fileno())

    def read(self, run_id: str) -> dict[str, Any] | None:
        if not self.path.exists():
            return None
        with self._lock:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("run", {}).get("runId") == run_id:
                    return event
        return None


class HttpLineageSink:
    def __init__(self, url: str, timeout_s: float = 5.0) -> None:
        self.url = url
        self.timeout_s = timeout_s

    def emit(self, event: dict[str, Any]) -> None:
        response = httpx.post(self.url, json=event, timeout=self.timeout_s)
        response.raise_for_status()

    def read(self, run_id: str) -> dict[str, Any] | None:
        response = httpx.get(f"{self.url.rstrip('/')}/{run_id}", timeout=self.timeout_s)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        data: Any = response.json()
        return data if isinstance(data, dict) else None


def build_sink(settings: Settings | None = None) -> LineageSink:
    settings = settings or get_settings()
    if settings.lineage_sink == "http":
        return HttpLineageSink(settings.lineage_http_url)
    return JsonlLineageSink(settings.lineage_path)


class LineageTracker:
    """Creates and emits provenance events; never mutates domain data."""

    FACET_PREFIX = "swl"

    def __init__(
        self,
        sink: LineageSink | None = None,
        namespace: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.sink = sink or build_sink(self.settings)
        self.namespace = namespace or self.settings.lineage_namespace

    @staticmethod
    def new_run_id(seed: str | None = None) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, seed) if seed else uuid.uuid4())

    def record(
        self,
        *,
        transformer: str,
        version: str,
        source: str,
        inputs: list[str],
        outputs: list[str],
        run_id: str | None = None,
        quality: QualityReport | None = None,
        carbon: CarbonRecord | None = None,
        metadata: dict[str, Any] | None = None,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
        failed: bool = False,
    ) -> dict[str, Any]:
        metadata = metadata or {}
        started_at = started_at or datetime.now(timezone.utc)
        ended_at = ended_at or datetime.now(timezone.utc)
        duration_ms = max(0.0, (ended_at - started_at).total_seconds() * 1000)
        run = run_id or self.new_run_id(f"{transformer}:{source}:{started_at.isoformat()}")

        def dataset(name: str, is_output: bool) -> dict[str, Any]:
            facets: dict[str, Any] = {
                f"{self.FACET_PREFIX}:source": {
                    "_producer": "https://smart-worklife.ai/lineage/v1",
                    "_schemaURL": "https://openlineage.io/facet/source/v1",
                    "system": source,
                    "dataset": name,
                }
            }
            if is_output and quality is not None:
                facets[f"{self.FACET_PREFIX}:dataQuality"] = {
                    "_producer": "https://smart-worklife.ai/lineage/v1",
                    "_schemaURL": "https://smart-worklife.ai/facets/dataQuality/v1",
                    "passed": quality.passed,
                    "transformer_version": quality.transformer_version,
                    "evaluated_at": quality.evaluated_at.isoformat(),
                    "checks": [check.model_dump(mode="json") for check in quality.checks],
                }
            return {
                "namespace": self.namespace,
                "name": name,
                "facets": facets,
            }

        event: dict[str, Any] = {
            "eventType": "FAIL" if failed else "COMPLETE",
            "eventTime": ended_at.isoformat(),
            "run": {
                "runId": run,
                "facets": {
                    f"{self.FACET_PREFIX}:transformer": {
                        "_producer": "https://smart-worklife.ai/lineage/v1",
                        "_schemaURL": "https://smart-worklife.ai/facets/transformer/v1",
                        "name": transformer,
                        "version": version,
                        "source": source,
                        "policy_fingerprint": self.settings.guardrail_fingerprint(),
                        "metadata": {key: str(value) for key, value in metadata.items()},
                    },
                    f"{self.FACET_PREFIX}:duration": {
                        "_producer": "https://smart-worklife.ai/lineage/v1",
                        "duration_ms": round(duration_ms, 3),
                    },
                },
            },
            "job": {
                "namespace": self.namespace,
                "name": transformer,
                "facets": {"jobType": {"jobType": "BATCH" if transformer != "api.optimize" else "SERVICE"}},
            },
            "inputs": [dataset(name, False) for name in inputs],
            "outputs": [dataset(name, True) for name in outputs],
        }
        if carbon is not None:
            event["run"]["facets"][f"{self.FACET_PREFIX}:carbon"] = {
                "_producer": "https://smart-worklife.ai/lineage/v1",
                "_schemaURL": "https://smart-worklife.ai/facets/carbon/v1",
                **carbon.to_facet(),
            }
        try:
            self.sink.emit(event)
        except Exception as exc:
            # Auditing must be observable; governance failures are never silent.
            log_event(logger, "lineage.emit_failure", level=logging.ERROR, error=str(exc), run_id=run)
            raise LineageError(f"failed to emit lineage event: {exc}") from exc
        log_event(logger, "lineage.recorded", run_id=run, transformer=transformer, quality=quality.passed if quality else None)
        return event

    def get(self, run_id: str) -> dict[str, Any] | None:
        return self.sink.read(run_id)
