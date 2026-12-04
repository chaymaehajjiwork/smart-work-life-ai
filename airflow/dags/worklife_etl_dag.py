"""Airflow 2.x DAG: ingest -> PII mask -> quality gate -> dbt -> features -> drift.

The DAG never passes raw personal data between tasks: XCom only contains scrubbed
payloads and aggregate metrics. Each task emits an OpenLineage event.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings  # noqa: E402
from src.domain import BehavioralEvent, Constraints, ScheduleEvent  # noqa: E402
from src.governance.data_lineage import LineageTracker  # noqa: E402
from src.governance.pii_scrubber import PIIScrubber  # noqa: E402
from src.governance.quality import (  # noqa: E402
    QualityValidator,
    default_behavior_suite,
    default_schedule_suite,
)
from src.ml.drift_monitor import DriftMonitor  # noqa: E402
from src.ml.feature_store import (  # noqa: E402
    BASELINE_MODEL_VERSION,
    CognitiveLoadScorer,
    FeatureVectorEngine,
    SQLiteFeatureStore,
)

DEFAULT_ARGS = {
    "owner": "data-engineering",
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "execution_timeout": timedelta(minutes=30),
}


def _load_source(**_: Any) -> dict[str, Any]:
    """Read streams from an HTTP endpoint or a local JSON file; fail if unconfigured."""
    url = os.getenv("SWL_SOURCE_URL")
    path = os.getenv("SWL_SOURCE_EVENTS_PATH")
    if url:
        response = httpx.get(url, timeout=30)
        response.raise_for_status()
        payload = response.json()
    elif path:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    else:
        raise RuntimeError("Configure SWL_SOURCE_URL or SWL_SOURCE_EVENTS_PATH for ingestion")
    return {"events": payload.get("events", []), "behaviors": payload.get("behaviors", [])}


def _mask_pii(ti: Any, **_: Any) -> dict[str, Any]:
    raw = ti.xcom_pull(task_ids="ingest_streams")
    scrubber = PIIScrubber()
    scrubbed = [scrubber.scrub_event(ScheduleEvent.model_validate(row)).event.model_dump(mode="json") for row in raw["events"]]
    if not all(scrubber.scrub_event(ScheduleEvent.model_validate(row)).safe for row in raw["events"]):
        raise ValueError("PII verification failed; halting before dbt/vector/LLM stages")
    LineageTracker().record(
        transformer="airflow.mask_pii",
        version=scrubber.VERSION,
        source="airflow",
        inputs=["raw://schedule_events"],
        outputs=["scrubbed://schedule_events"],
        metadata={"events": len(scrubbed)},
    )
    return {"events": scrubbed, "behaviors": raw["behaviors"]}


def _quality_gate(ti: Any, **_: Any) -> dict[str, Any]:
    payload = ti.xcom_pull(task_ids="mask_pii")
    validator = QualityValidator()
    schedule = validator.validate(payload["events"], default_schedule_suite(), "airflow.schedule")
    behavior = validator.validate(payload["behaviors"], default_behavior_suite(), "airflow.behavior")
    report = {
        "schedule_passed": schedule.passed,
        "behavior_passed": behavior.passed,
        "schedule_checks": [item.model_dump(mode="json") for item in schedule.checks],
        "behavior_checks": [item.model_dump(mode="json") for item in behavior.checks],
    }
    LineageTracker().record(
        transformer="airflow.quality_gate",
        version=validator.transformer_version,
        source="airflow",
        inputs=["scrubbed://schedule_events"],
        outputs=["quality://validated"],
        quality=schedule,
        metadata={"behavior_passed": behavior.passed},
    )
    if not (schedule.passed and behavior.passed):
        raise ValueError(f"Data quality gate failed: {report}")
    return report


def _register_features(ti: Any, **_: Any) -> dict[str, Any]:
    payload = ti.xcom_pull(task_ids="mask_pii")
    settings = get_settings()
    events = [ScheduleEvent.model_validate(row) for row in payload["events"]]
    behaviors = [BehavioralEvent.model_validate(row) for row in payload["behaviors"]]
    reference = max((item.ts for item in behaviors), default=datetime.now(timezone.utc))
    engine, scorer = FeatureVectorEngine(), CognitiveLoadScorer()
    vector = engine.compute(events, behaviors, reference, Constraints.from_settings(settings))
    assessment = scorer.score(vector, reference)
    SQLiteFeatureStore(settings=settings).write("airflow_batch", reference, vector)
    LineageTracker(settings=settings).record(
        transformer="airflow.register_features",
        version=BASELINE_MODEL_VERSION,
        source="airflow",
        inputs=["quality://validated"],
        outputs=["feature://airflow_batch/cognitive_load"],
        metadata={"load_score": assessment.load_score},
    )
    try:
        import mlflow  # type: ignore[import-not-found]

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment)
        with mlflow.start_run(run_name=f"airflow-{reference.date()}"):
            mlflow.log_params(vector.to_dict())
            mlflow.log_metrics({"cognitive_load": assessment.load_score})
    except Exception as exc:
        # MLflow is an observability adjunct, not a correctness dependency.
        print(f"MLflow logging unavailable: {exc}")
    return assessment.model_dump(mode="json")


def _drift_check(ti: Any, **_: Any) -> dict[str, Any]:
    settings = get_settings()
    store = SQLiteFeatureStore(settings=settings)
    history = store.history(
        "airflow_batch",
        datetime.now(timezone.utc) - timedelta(days=30),
        datetime.now(timezone.utc),
    )
    if len(history) < 10:
        return {"status": "insufficient_baseline", "rows": len(history)}
    rows = [vector.to_dict() for _, vector in history]
    monitor = DriftMonitor().fit(rows[:-1])
    report = monitor.evaluate(rows[-1:])
    if report.overall_drifted:
        print(f"DRIFT DETECTED: {[f.feature for f in report.features if f.drifted]}")
    return report.to_dict()


with DAG(
    dag_id="worklife_pipeline",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["privacy", "mlops", "worklife"],
    doc_md=__doc__,
) as dag:
    ingest = PythonOperator(task_id="ingest_streams", python_callable=_load_source)
    mask = PythonOperator(task_id="mask_pii", python_callable=_mask_pii)
    quality = PythonOperator(task_id="quality_gate", python_callable=_quality_gate)
    dbt_run = BashOperator(
        task_id="dbt_transform",
        bash_command=(
            f"cd {PROJECT_ROOT}/dbt_project && "
            "dbt deps && dbt run --profiles-dir . && dbt test --profiles-dir ."
        ),
    )
    features = PythonOperator(task_id="register_features", python_callable=_register_features)
    drift = PythonOperator(task_id="drift_check", python_callable=_drift_check)

    ingest >> mask >> quality >> dbt_run >> features >> drift
