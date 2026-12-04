"""Tamper-evident, append-only audit trail for agent and Google API actions.

Every record is chained with SHA-256 (``hash_n`` = SHA256(hash_n-1 + payload)), fsync'd
to a JSONL file and contains **hashes/pseudonyms only**. Raw user text, event titles,
attendee identifiers and tool payloads never enter the audit sink: callers pass either a
pre-computed digest or a value which is scrubbed before serialization.

The logger is deliberately independent from the lineage sink. Lineage explains *how data
changed*; the audit trail explains *who authorised which action and why*. Both are needed
for RGPD / Law 09-08 accountability.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from pydantic import Field

from src.config import Settings, get_settings
from src.domain import StrictModel
from src.governance.pii_scrubber import PIILeakError, PIIScrubber
from src.observability import get_logger, log_event

logger = get_logger(__name__)

AuditDecision = Literal["allowed", "denied", "executed", "failed", "skipped"]
AuditActorKind = Literal["user", "agent", "system", "tool"]


class AuditActor(StrictModel):
    """Pseudonymous actor. ``id`` must be an internal identifier, never an email/name."""

    kind: AuditActorKind
    id: str = Field(min_length=1, max_length=128)
    consent_ref: str | None = Field(default=None, max_length=128)


class AuditEvent(StrictModel):
    """One immutable audit record. Unknown fields are rejected by ``StrictModel``."""

    event_id: str = Field(min_length=1, max_length=128)
    run_id: str = Field(min_length=1, max_length=128)
    recorded_at: datetime
    actor: AuditActor
    action: str = Field(min_length=1, max_length=128)
    resource: str = Field(min_length=1, max_length=256)
    decision: AuditDecision
    reason: str = Field(default="", max_length=1024)
    pii_scrubbed: bool = True
    tokens_issued: int = Field(default=0, ge=0)
    input_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    output_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    carbon_gco2eq: float = Field(default=0.0, ge=0)
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    previous_hash: str = Field(default="0" * 64, pattern=r"^[0-9a-f]{64}$")
    event_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


def canonical_digest(payload: Any) -> str:
    """SHA-256 of a canonical representation; useful for hashing without storing input."""
    if isinstance(payload, str):
        material = payload
    elif isinstance(payload, (bytes, bytearray)):
        material = bytes(payload).hex()
    else:
        material = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class AuditIntegrityError(RuntimeError):
    """Raised when the append-only chain is truncated, edited or reordered."""


class AuditLogger:
    """Append-only, integrity-checked audit sink with automatic PII scrubbing."""

    GENESIS_HASH = "0" * 64

    def __init__(
        self,
        path: str | Path | None = None,
        scrubber: PIIScrubber | None = None,
        settings: Settings | None = None,
    ) -> None:
        resolved = settings or get_settings()
        self.path = Path(path or resolved.audit_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.scrubber = scrubber or PIIScrubber(resolved)
        self._lock = threading.RLock()
        self._last_hash = self._read_last_hash()

    # -- PII-safe normalization -------------------------------------------------

    def _clean(self, value: str) -> str:
        if not isinstance(value, str):
            raise TypeError("audit text fields must be strings")
        result = self.scrubber.scrub_text(value)
        if not result.safe:
            raise PIILeakError("audit record contains residual PII")
        return result.text

    def _clean_metadata(
        self, metadata: Mapping[str, str | int | float | bool | None] | None
    ) -> dict[str, str | int | float | bool | None]:
        cleaned: dict[str, str | int | float | bool | None] = {}
        for key, raw in (metadata or {}).items():
            key_clean = self._clean(str(key))
            if isinstance(raw, str):
                result = self.scrubber.scrub_text(raw)
                if not result.safe:
                    raise PIILeakError(f"audit metadata {key!r} contains residual PII")
                cleaned[key_clean] = result.text
            elif raw is None or isinstance(raw, (int, float, bool)):
                cleaned[key_clean] = raw
            else:  # pragma: no cover - protected by type hints, kept defensive
                raise TypeError(f"unsupported audit metadata type: {type(raw).__name__}")
        return cleaned

    # -- Append-only chain ------------------------------------------------------

    @staticmethod
    def _event_hash(event: AuditEvent, previous_hash: str) -> str:
        unsigned = event.model_dump(exclude={"previous_hash", "event_hash"}, mode="json")
        material = f"{previous_hash}|{json.dumps(unsigned, sort_keys=True, separators=(',', ':'), ensure_ascii=False)}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def _read_last_hash(self) -> str:
        if not self.path.exists():
            return self.GENESIS_HASH
        last = self.GENESIS_HASH
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                event = AuditEvent.model_validate_json(line)
            except Exception:  # a corrupt tail must not silently reset the chain
                continue
            last = event.event_hash
        return last

    def record(
        self,
        *,
        run_id: str,
        actor: AuditActor,
        action: str,
        resource: str,
        decision: AuditDecision,
        reason: str = "",
        input_payload: Any | None = None,
        output_payload: Any | None = None,
        carbon_gco2eq: float = 0.0,
        metadata: Mapping[str, str | int | float | bool | None] | None = None,
        event_id: str | None = None,
        recorded_at: datetime | None = None,
    ) -> AuditEvent:
        """Append one scrubbed record and return it with its chain hash."""
        import uuid

        now = recorded_at or datetime.now(timezone.utc)
        clean_reason = self._clean(reason)
        clean_metadata = self._clean_metadata(metadata)
        tokens_issued = sum(
            len(self.scrubber.scrub_text(value).detections)
            for value in [clean_reason, *[v for v in clean_metadata.values() if isinstance(v, str)]]
        )
        base = {
            "event_id": event_id or f"audit-{uuid.uuid4()}",
            "run_id": run_id,
            "recorded_at": now,
            "actor": actor,
            "action": self._clean(action),
            "resource": self._clean(resource),
            "decision": decision,
            "reason": clean_reason,
            "pii_scrubbed": True,
            "tokens_issued": tokens_issued,
            "input_sha256": canonical_digest(input_payload) if input_payload is not None else None,
            "output_sha256": canonical_digest(output_payload) if output_payload is not None else None,
            "carbon_gco2eq": max(0.0, float(carbon_gco2eq)),
            "metadata": clean_metadata,
        }
        with self._lock:
            previous = self._last_hash
            event = AuditEvent(**base, previous_hash=previous, event_hash=self.GENESIS_HASH)
            event = event.model_copy(update={"event_hash": self._event_hash(event, previous)})
            line = event.model_dump_json()
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                import os

                os.fsync(handle.fileno())
            self._last_hash = event.event_hash
        log_event(
            logger,
            "audit.recorded",
            run_id=run_id,
            action=event.action,
            decision=decision,
            event_hash=event.event_hash[:12],
        )
        return event

    # -- Verification / retrieval ----------------------------------------------

    def events(self, run_id: str | None = None) -> list[AuditEvent]:
        if not self.path.exists():
            return []
        found: list[AuditEvent] = []
        with self._lock:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    event = AuditEvent.model_validate_json(line)
                except Exception:
                    continue
                if run_id is None or event.run_id == run_id:
                    found.append(event)
        return found

    def read(self, run_id: str) -> list[AuditEvent]:
        return self.events(run_id)

    def find(self, metadata_key: str, metadata_value: str | int | float | bool) -> list[AuditEvent]:
        return [
            event
            for event in self.events()
            if event.metadata.get(metadata_key) == metadata_value
        ]

    def verify_chain(self) -> bool:
        """Return False if any record was edited, removed or reordered."""
        events = self.events()
        previous = self.GENESIS_HASH
        for event in events:
            if event.previous_hash != previous:
                return False
            if self._event_hash(event, previous) != event.event_hash:
                return False
            previous = event.event_hash
        return True

    def summary(self, run_id: str) -> dict[str, float | int]:
        selected = self.events(run_id)
        return {
            "records": len(selected),
            "denied": sum(1 for event in selected if event.decision == "denied"),
            "executed": sum(1 for event in selected if event.decision == "executed"),
            "gco2eq": round(sum(event.carbon_gco2eq for event in selected), 6),
        }


__all__: Sequence[str] = [
    "AuditActor",
    "AuditEvent",
    "AuditIntegrityError",
    "AuditLogger",
    "canonical_digest",
]
