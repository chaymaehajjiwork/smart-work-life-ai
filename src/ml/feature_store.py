"""Point-in-time-correct feature store and transparent cognitive-load scoring.

The scorer is intentionally additive and linear. Every point of the final score is
attributable to a named factor with an observed value, a healthy baseline and a weight.
This makes the model auditable and lets the XAI layer give exact (not sampled) reasons.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Literal

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.config import Settings, get_settings
from src.domain import (
    BehavioralEvent,
    Constraints,
    FeatureVector,
    LoadAssessment,
    ScheduleEvent,
    ScoredFactor,
    Severity,
)


def _naive(value: datetime) -> datetime:
    return value.replace(tzinfo=None) if value.tzinfo is not None else value


def _round(value: float) -> float:
    return round(float(value), 4)


@dataclass(frozen=True)
class _FeatureSpec:
    name: str
    label: str
    category: Literal["schedule", "behavioral", "recovery"]
    baseline: float
    weight: float
    clip: float
    evidence: str


# Weights are points per unit of deviation from a healthy baseline.
# Negative weight == feature is protective when above baseline.
FEATURE_SPECS: tuple[_FeatureSpec, ...] = (
    _FeatureSpec("meeting_hours", "Meeting hours", "schedule", 2.0, 5.5, 8.0, "{observed:.1f}h scheduled vs {baseline:.1f}h healthy ceiling"),
    _FeatureSpec("consecutive_meeting_hours", "Back-to-back meeting hours", "schedule", 1.0, 7.0, 6.0, "{observed:.1f}h in uninterrupted runs vs {baseline:.1f}h recommended"),
    _FeatureSpec("focus_hours", "Deep-work hours", "schedule", 2.0, -3.5, 6.0, "{observed:.1f}h protected focus vs {baseline:.1f}h target"),
    _FeatureSpec("context_switches", "Context switches", "schedule", 4.0, 1.4, 12.0, "{observed:.0f} category switches vs {baseline:.0f} tolerated"),
    _FeatureSpec("short_gaps", "Sub-15-minute gaps", "schedule", 2.0, 1.1, 12.0, "{observed:.0f} rushed transitions vs {baseline:.0f} tolerated"),
    _FeatureSpec("after_hours_minutes", "Outside-hours work", "schedule", 0.0, 0.10, 180.0, "{observed:.0f} min outside working window"),
    _FeatureSpec("fragmentation_index", "Fragmentation", "schedule", 0.30, 11.0, 1.0, "index {observed:.2f} vs {baseline:.2f} healthy"),
    _FeatureSpec("sleep_hours", "Sleep", "behavioral", 7.5, -4.2, 4.0, "{observed:.1f}h sleep vs {baseline:.1f}h target"),
    _FeatureSpec("interruptions", "Interruptions", "behavioral", 4.0, 1.2, 20.0, "{observed:.0f} interruptions vs {baseline:.0f} tolerated"),
    _FeatureSpec("mood_proxy", "Self-reported mood", "behavioral", 3.5, -2.5, 3.0, "mood {observed:.1f}/5 vs {baseline:.1f}/5 baseline"),
    _FeatureSpec("hrv_ms", "HRV", "behavioral", 65.0, -0.02, 40.0, "HRV {observed:.0f}ms vs {baseline:.0f}ms personal baseline"),
    _FeatureSpec("recovery_minutes", "Recovery gaps", "recovery", 60.0, -0.05, 180.0, "{observed:.0f} min of real recovery vs {baseline:.0f} min target"),
)

BASELINE_MODEL_VERSION = "cognitive-load-linear-v1"


class FeatureVectorEngine:
    """Derives cognitive-load features from raw schedule and behavioural streams."""

    def compute(
        self,
        events: Iterable[ScheduleEvent],
        behaviors: Iterable[BehavioralEvent],
        reference_time: datetime,
        constraints: Constraints,
    ) -> FeatureVector:
        day_events = [e for e in events if e.start.date() == reference_time.date()]
        day_events.sort(key=lambda e: (e.start, e.id))
        history = [b for b in behaviors if _naive(b.ts) <= _naive(reference_time)]
        latest: dict[str, float] = {}
        for behavior in sorted(history, key=lambda b: b.ts):
            latest[behavior.kind] = behavior.value

        total_minutes = sum(event.duration_minutes for event in day_events)
        meeting_minutes = sum(e.duration_minutes for e in day_events if e.category == "meeting")
        focus_minutes = sum(e.duration_minutes for e in day_events if e.category == "focus")

        runs: list[tuple[int, int, float]] = []  # (start_idx, end_idx, duration)
        index = 0
        while index < len(day_events):
            if day_events[index].category != "meeting":
                index += 1
                continue
            run_start = index
            run_end = index
            run_minutes = day_events[index].duration_minutes
            while run_end + 1 < len(day_events):
                nxt = day_events[run_end + 1]
                gap = (nxt.start - day_events[run_end].end).total_seconds() / 60.0
                if nxt.category != "meeting" or gap < 0 or gap >= 10:
                    break
                run_minutes += gap + nxt.duration_minutes
                run_end += 1
            runs.append((run_start, run_end, run_minutes))
            index = run_end + 1

        max_run = max((run[2] for run in runs), default=0.0)
        consecutive_minutes = sum(run[2] for run in runs if run[1] > run[0])

        gaps: list[float] = []
        for previous, current in zip(day_events, day_events[1:]):
            gap = (current.start - previous.end).total_seconds() / 60.0
            gaps.append(gap)
        short_gaps = sum(1 for gap in gaps if 0 < gap < 15)
        recovery_minutes = sum(min(gap, 90.0) for gap in gaps if gap >= 15)
        context_switches = sum(
            1
            for previous, current, gap in zip(day_events, day_events[1:], gaps)
            if previous.category != current.category and 0 <= gap <= 60
        )

        after_hours = sum(self._outside_hours(event, constraints) for event in day_events)

        return FeatureVector(
            meeting_hours=_round(meeting_minutes / 60),
            focus_hours=_round(focus_minutes / 60),
            consecutive_meeting_hours=_round(consecutive_minutes / 60),
            max_consecutive_minutes=_round(max_run),
            context_switches=float(context_switches),
            short_gaps=float(short_gaps),
            recovery_minutes=_round(recovery_minutes),
            after_hours_minutes=_round(after_hours),
            fragmentation_index=_round(short_gaps / max(1, len(day_events) - 1)),
            sleep_hours=_round(latest.get("sleep_hours", 7.5)),
            interruptions=_round(latest.get("interruptions", 4.0)),
            mood_proxy=_round(latest.get("mood", 3.5)),
            hrv_ms=_round(latest.get("hrv_ms", 65.0)),
            screen_minutes=_round(latest.get("screen_minutes", 0.0)),
            scheduled_hours=_round(total_minutes / 60),
        )

    @staticmethod
    def _outside_hours(event: ScheduleEvent, constraints: Constraints) -> float:
        day = event.start.date()
        window_start = datetime.combine(day, constraints.earliest_start)
        window_end = datetime.combine(day, constraints.latest_end)
        start, end = _naive(event.start), _naive(event.end)
        if end <= window_start or start >= window_end:
            return event.duration_minutes
        outside = 0.0
        if start < window_start:
            outside += (window_start - start).total_seconds() / 60
        if end > window_end:
            outside += (end - window_end).total_seconds() / 60
        return outside


class CognitiveLoadScorer:
    """Computes a 0-100 cognitive load score with exact additive attribution."""

    def __init__(self, base_score: float = 20.0, specs: tuple[_FeatureSpec, ...] = FEATURE_SPECS) -> None:
        self.base_score = base_score
        self.specs = specs

    def score(self, vector: FeatureVector, computed_at: datetime | None = None) -> LoadAssessment:
        values = vector.to_dict()
        factors: list[ScoredFactor] = []
        for spec in self.specs:
            observed = float(values[spec.name])
            delta = max(-spec.clip, min(spec.clip, observed - spec.baseline))
            contribution = round(spec.weight * delta, 3)
            factors.append(
                ScoredFactor(
                    name=spec.name,
                    label=spec.label,
                    category=spec.category,
                    weight=spec.weight,
                    observed=_round(observed),
                    baseline=_round(spec.baseline),
                    contribution=contribution,
                    evidence=spec.evidence.format(observed=observed, baseline=spec.baseline),
                )
            )
        raw = self.base_score + sum(factor.contribution for factor in factors)
        score = round(min(100.0, max(0.0, raw)), 2)
        return LoadAssessment(
            load_score=score,
            severity=self._severity(score),
            factors=factors,
            baseline_model_version=BASELINE_MODEL_VERSION,
            computed_at=computed_at or datetime.now(timezone.utc),
            notes=[
                "Additive linear attribution; contributions are not causal estimates.",
                "Personal baselines are used when sufficient behavioral history exists.",
            ],
        )

    @staticmethod
    def _severity(score: float) -> Severity:
        if score < 35:
            return "low"
        if score < 60:
            return "moderate"
        if score < 80:
            return "high"
        return "critical"


class SQLiteFeatureStore:
    """Versioned, point-in-time-correct online/offline feature store on SQLite."""

    def __init__(self, dsn: str | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.dsn = dsn or self.settings.feature_db
        if self.dsn.startswith("sqlite:///"):
            raw_path = self.dsn.removeprefix("sqlite:///")
            Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
        self.engine: Engine = create_engine(self.dsn, future=True)
        self._initialise()

    def _initialise(self) -> None:
        with self.engine.begin() as connection:
            connection.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS feature_rows (
                        entity_id TEXT NOT NULL,
                        feature_group TEXT NOT NULL,
                        version TEXT NOT NULL,
                        event_time TEXT NOT NULL,
                        ingested_at TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        PRIMARY KEY (entity_id, feature_group, version, event_time)
                    )
                    """
                )
            )
            connection.execute(
                text("CREATE INDEX IF NOT EXISTS idx_feature_lookup ON feature_rows(entity_id, feature_group, version, event_time)")
            )

    def write(
        self,
        entity_id: str,
        event_time: datetime,
        vector: FeatureVector,
        feature_group: str = "cognitive_load",
        version: str = BASELINE_MODEL_VERSION,
    ) -> None:
        payload = json.dumps(vector.to_dict(), sort_keys=True)
        with self.engine.begin() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO feature_rows (entity_id, feature_group, version, event_time, ingested_at, payload)
                    VALUES (:entity, :group, :version, :event_time, :ingested_at, :payload)
                    ON CONFLICT(entity_id, feature_group, version, event_time)
                    DO UPDATE SET ingested_at = excluded.ingested_at, payload = excluded.payload
                    """
                ),
                {
                    "entity": entity_id,
                    "group": feature_group,
                    "version": version,
                    "event_time": event_time.isoformat(),
                    "ingested_at": datetime.now(timezone.utc).isoformat(),
                    "payload": payload,
                },
            )

    def as_of(
        self,
        entity_id: str,
        as_of: datetime,
        feature_group: str = "cognitive_load",
        version: str = BASELINE_MODEL_VERSION,
    ) -> FeatureVector | None:
        """Point-in-time join: only features with event_time <= as_of are visible."""
        with self.engine.connect() as connection:
            row = connection.execute(
                text(
                    """
                    SELECT payload FROM feature_rows
                    WHERE entity_id = :entity AND feature_group = :group AND version = :version
                      AND event_time <= :as_of
                    ORDER BY event_time DESC LIMIT 1
                    """
                ),
                {
                    "entity": entity_id,
                    "group": feature_group,
                    "version": version,
                    "as_of": as_of.isoformat(),
                },
            ).fetchone()
        return FeatureVector.model_validate(json.loads(row[0])) if row else None

    def history(
        self,
        entity_id: str,
        start: datetime,
        end: datetime,
        feature_group: str = "cognitive_load",
        version: str = BASELINE_MODEL_VERSION,
    ) -> list[tuple[datetime, FeatureVector]]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                text(
                    """
                    SELECT event_time, payload FROM feature_rows
                    WHERE entity_id = :entity AND feature_group = :group AND version = :version
                      AND event_time BETWEEN :start AND :end
                    ORDER BY event_time
                    """
                ),
                {"entity": entity_id, "group": feature_group, "version": version,
                 "start": start.isoformat(), "end": end.isoformat()},
            ).fetchall()
        return [(datetime.fromisoformat(row[0]), FeatureVector.model_validate(json.loads(row[1]))) for row in rows]

    def purge_before(self, cutoff: datetime) -> int:
        with self.engine.begin() as connection:
            result = connection.execute(text("DELETE FROM feature_rows WHERE event_time < :cutoff"), {"cutoff": cutoff.isoformat()})
            return int(result.rowcount or 0)
