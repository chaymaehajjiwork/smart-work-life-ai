"""Pipeline tests: feature math, quality contracts, retrieval, drift and provenance."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

import pytest

from src.agent.tools import CalendarOptimizer
from src.config import Settings
from src.domain import Constraints, FeatureVector
from src.governance.data_lineage import JsonlLineageSink, LineageTracker
from src.governance.pii_scrubber import PIIScrubber
from src.governance.quality import QualityValidator, default_behavior_suite, default_schedule_suite
from src.ml.drift_monitor import DriftMonitor
from src.ml.feature_store import CognitiveLoadScorer, FeatureVectorEngine, SQLiteFeatureStore
from src.vector.chunker import RecursiveChunker, ScrubbedDocument
from src.vector.store import HashingEmbedding, LocalVectorStore, VectorRecord

from tests.conftest import REFERENCE, make_behaviors, make_event


def test_feature_engine_detects_consecutive_meetings_and_after_hours(settings: Settings) -> None:
    events = [
        make_event("m1", "Design sync", REFERENCE + timedelta(hours=1), 90),
        make_event("m2", "Client review", REFERENCE + timedelta(hours=1, minutes=95), 60),
        make_event("f1", "Deep work", REFERENCE + timedelta(hours=6), 90, "focus"),
        make_event("m3", "Late board call", REFERENCE + timedelta(hours=11, minutes=30), 60),
    ]
    vector = FeatureVectorEngine().compute(
        events, make_behaviors(), REFERENCE + timedelta(hours=12), Constraints.from_settings(settings)
    )
    assert vector.meeting_hours == pytest.approx(3.5)
    assert vector.focus_hours == pytest.approx(1.5)
    assert vector.consecutive_meeting_hours == pytest.approx(2.5833, abs=0.001)
    assert vector.max_consecutive_minutes == pytest.approx(155.0)
    assert vector.after_hours_minutes > 0
    assert vector.sleep_hours == pytest.approx(6.2)


def test_scorer_is_exactly_additive_and_attributable() -> None:
    vector = FeatureVector(
        meeting_hours=4.0,
        focus_hours=1.0,
        sleep_hours=6.0,
        interruptions=8.0,
        mood_proxy=3.0,
    )
    assessment = CognitiveLoadScorer().score(vector, datetime.now(timezone.utc))
    assert assessment.load_score == pytest.approx(
        min(100.0, 20.0 + sum(factor.contribution for factor in assessment.factors)), abs=0.01
    )
    assert {factor.name for factor in assessment.factors} >= {"meeting_hours", "sleep_hours"}
    assert assessment.severity in {"low", "moderate", "high", "critical"}


def test_feature_store_is_point_in_time_correct(settings: Settings) -> None:
    store = SQLiteFeatureStore(settings=settings)
    early = REFERENCE + timedelta(hours=1)
    late = REFERENCE + timedelta(hours=3)
    store.write("employee-1", early, FeatureVector(meeting_hours=1.0))
    store.write("employee-1", late, FeatureVector(meeting_hours=5.0))
    assert store.as_of("employee-1", REFERENCE + timedelta(hours=2)).meeting_hours == 1.0  # type: ignore[union-attr]
    assert store.as_of("employee-1", early + timedelta(minutes=1)) is not None
    assert store.as_of("employee-1", REFERENCE + timedelta(hours=4)).meeting_hours == 5.0  # type: ignore[union-attr]
    assert len(store.history("employee-1", REFERENCE, REFERENCE + timedelta(days=1))) == 2
    assert store.purge_before(early + timedelta(minutes=1)) == 1


def test_quality_suite_blocks_invalid_rows() -> None:
    validator = QualityValidator()
    valid = [
        {
            "id": "a",
            "title": "Standup",
            "start": "2026-11-27T09:00:00",
            "end": "2026-11-27T09:30:00",
            "category": "meeting",
        }
    ]
    assert validator.validate(valid, default_schedule_suite()).passed
    invalid = [
        {"id": "a", "title": "", "start": "2026-11-27T10:00:00", "end": "2026-11-27T09:00:00", "category": "talk"},
        {"id": "a", "title": "x", "start": "2026-11-27T11:00:00", "end": "2026-11-27T11:30:00", "category": "other"},
    ]
    report = validator.validate(invalid, default_schedule_suite())
    assert not report.passed
    assert any(not check.passed for check in report.failed_checks)
    assert validator.validate([], default_behavior_suite()).passed


def test_ge_suite_export_contains_expectations() -> None:
    suite = default_schedule_suite().to_ge_suite()
    assert suite["expectation_suite_name"] == "schedule_events_v1"
    assert any(item["expectation_type"] == "expect_column_values_to_be_unique" for item in suite["expectations"])


def test_pii_tokenisation_is_irreversible_and_detects_names() -> None:
    scrubber = PIIScrubber()
    raw = "Review with Jean Dupont from Acme Corp: jean.dupont@acme.fr phone +33 6 12 34 56 78"
    result = scrubber.scrub_text(raw)
    assert result.safe
    assert raw not in result.text
    assert "jean.dupont@acme.fr" not in result.text
    assert "[PII_EMAIL_" in result.text
    assert result.original_sha256 == hashlib.sha256(raw.encode()).hexdigest()
    assert any(detection.kind == "PERSON" for detection in result.detections)
    second = scrubber.scrub_text(raw)
    assert [d.token for d in result.detections] == [d.token for d in second.detections]


def test_hybrid_retrieval_uses_scrubbed_chunks() -> None:
    scrubber = PIIScrubber()
    text = "Protected recovery policy. " * 40 + "Meetings longer than ninety minutes require a fifteen minute break."
    scrub_result = scrubber.scrub_text(text)
    document = ScrubbedDocument(doc_id="policy-1", text=text, source="handbook", scrub_result=scrub_result, safe=scrub_result.safe)
    chunks = RecursiveChunker(chunk_size=60, overlap=10).chunk(document)
    assert len(chunks) > 1
    assert all(chunk.metadata["pii_scrubbed"] == "true" for chunk in chunks)
    embedding = HashingEmbedding(128)
    store = LocalVectorStore(128)
    store.index_chunks(chunks, embedding.embed([chunk.text for chunk in chunks]))
    hits = store.search("ninety minute meeting recovery break", embedding.embed(["ninety minute meeting recovery break"])[0], top_k=3)
    assert hits and all(hit.id.startswith("policy") or len(hit.id) == 20 for hit in hits)


def test_chunker_refuses_unsafe_document() -> None:
    scrubber = PIIScrubber()
    result = scrubber.scrub_text("Contact bob@example.com")
    document = ScrubbedDocument(doc_id="bad", text="raw text", source="test", scrub_result=result, safe=False)
    with pytest.raises(ValueError, match="PII"):
        RecursiveChunker().chunk(document)


def test_drift_monitor_flags_distribution_shift() -> None:
    monitor = DriftMonitor().fit([{"meeting_hours": 2.0 + (i % 3) * 0.1} for i in range(50)])
    report = monitor.evaluate([{"meeting_hours": 9.0} for _ in range(20)])
    assert report.overall_drifted
    assert max(item.psi for item in report.features) > 0


def test_lineage_event_is_openlineage_shaped(settings: Settings, tmp_path) -> None:
    sink = JsonlLineageSink(tmp_path / "lineage.jsonl")
    tracker = LineageTracker(sink=sink, settings=settings)
    quality = QualityValidator().validate([], default_schedule_suite())
    event = tracker.record(
        transformer="test.transform",
        version="1.0.0",
        source="unit-test",
        inputs=["raw://a"],
        outputs=["scrubbed://b"],
        quality=quality,
        run_id="run-123",
    )
    assert event["eventType"] == "COMPLETE"
    assert event["run"]["runId"] == "run-123"
    assert "swl:dataQuality" in event["outputs"][0]["facets"]
    assert "swl:transformer" in event["run"]["facets"]
    assert tracker.get("run-123") == event


def test_optimizer_resolves_back_to_back_meetings(settings: Settings) -> None:
    scrubber = PIIScrubber()
    events = [
        scrubber.scrub_event(make_event(f"m{i}", f"Meeting {i}", REFERENCE + timedelta(hours=1, minutes=i * 55), 60))
        for i in range(4)
    ]
    constraints = Constraints.from_settings(settings)
    plan = CalendarOptimizer().optimize(events, constraints, REFERENCE)
    assert plan.feasible
    assert any(action.action_type == "add_break" for action in plan.actions)
    assert sorted(event.start for event in plan.events) == [event.start for event in plan.events]
