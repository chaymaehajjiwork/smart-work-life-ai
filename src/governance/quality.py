"""Great Expectations-style declarative validation with a local execution engine.

Suites are plain JSON (see ``dbt_project/expectations/*.json``) so the same contract can
be executed by Great Expectations in production or by the dependency-free validator in
CI/offline environments. ``to_ge_suite()`` emits a GE-compatible suite dictionary.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from pydantic import Field

from src.domain import CheckResult, QualityReport, ScheduleEvent, StrictModel

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ExpectationSpec(StrictModel):
    expectation_type: str
    column: str | None = None
    column_a: str | None = None
    column_b: str | None = None
    kwargs: dict[str, Any] = Field(default_factory=dict)
    meta: dict[str, Any] = Field(default_factory=dict)


class ExpectationSuite(StrictModel):
    name: str
    expectations: list[ExpectationSpec]

    @classmethod
    def from_json(cls, path: str | Path) -> ExpectationSuite:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(payload)

    def to_ge_suite(self) -> dict[str, Any]:
        expectations: list[dict[str, Any]] = []
        for spec in self.expectations:
            kwargs = dict(spec.kwargs)
            if spec.column:
                kwargs["column"] = spec.column
            if spec.column_a:
                kwargs["column_A"] = spec.column_a
            if spec.column_b:
                kwargs["column_B"] = spec.column_b
            expectations.append(
                {
                    "expectation_type": spec.expectation_type,
                    "kwargs": kwargs,
                    "meta": spec.meta,
                }
            )
        return {"expectation_suite_name": self.name, "expectations": expectations, "ge_data_context_version": 1}


def default_schedule_suite() -> ExpectationSuite:
    path = _PROJECT_ROOT / "dbt_project" / "expectations" / "schedule_expectations.json"
    if path.exists():
        return ExpectationSuite.from_json(path)
    return ExpectationSuite(name="schedule_events_default", expectations=[])  # pragma: no cover


def default_behavior_suite() -> ExpectationSuite:
    path = _PROJECT_ROOT / "dbt_project" / "expectations" / "behavior_expectations.json"
    if path.exists():
        return ExpectationSuite.from_json(path)
    return ExpectationSuite(name="behavior_events_default", expectations=[])  # pragma: no cover


def _value(row: dict[str, Any], column: str) -> Any:
    current: Any = row
    for part in column.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def _comparable(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return value
    return value


class QualityValidator:
    """Executes expectation suites against in-memory rows with strict reporting."""

    def __init__(self, transformer_version: str = "quality-1.0.0") -> None:
        self.transformer_version = transformer_version

    def validate(
        self,
        rows: Iterable[dict[str, Any]],
        suite: ExpectationSuite,
        source: str = "incoming_stream",
    ) -> QualityReport:
        materialised = [dict(row) for row in rows]
        checks: list[CheckResult] = []
        for spec in suite.expectations:
            check = self._run_check(materialised, spec)
            checks.append(check)
        passed = all(check.passed for check in checks if check.severity == "error")
        return QualityReport(
            source=source,
            passed=passed,
            checks=checks,
            row_count=len(materialised),
            evaluated_at=datetime.now().astimezone(),
            transformer_version=self.transformer_version,
        )

    def validate_events(self, events: Iterable[ScheduleEvent], suite: ExpectationSuite | None = None) -> QualityReport:
        return self.validate([event.model_dump(mode="json") for event in events], suite or default_schedule_suite(), "calendar")

    def _run_check(self, rows: list[dict[str, Any]], spec: ExpectationSpec) -> CheckResult:
        name = f"{spec.expectation_type}:{spec.column or spec.column_a or 'table'}"
        kwargs = spec.kwargs
        mostly = float(kwargs.get("mostly", 1.0))
        try:
            passed, observed, severity = self._evaluate(rows, spec)
            if not passed and mostly < 1.0:
                # Allow a bounded fraction of failures; recompute with tolerance.
                passed = self._allows_mostly(rows, spec, mostly)
            return CheckResult(
                name=name,
                passed=passed,
                details="expectation evaluated by native validator",
                severity=severity,
                observed_value=observed,
            )
        except Exception as exc:
            return CheckResult(name=name, passed=False, details=f"evaluation error: {exc}", severity="error")

    def _allows_mostly(self, rows: list[dict[str, Any]], spec: ExpectationSpec, mostly: float) -> bool:
        if not rows:
            return True
        successes = 0
        for row in rows:
            single = [row]
            ok, _, _ = self._evaluate(single, spec)
            successes += int(ok)
        return successes / len(rows) >= mostly

    def _evaluate(
        self, rows: list[dict[str, Any]], spec: ExpectationSpec
    ) -> tuple[bool, Any, str]:
        kind = spec.expectation_type
        kwargs = spec.kwargs
        column = spec.column or ""

        if kind == "expect_table_row_count_to_be_between":
            count = len(rows)
            low = kwargs.get("min_value", 0)
            high = kwargs.get("max_value", 10**9)
            return low <= count <= high, count, "error"

        if kind == "expect_column_values_to_not_be_null":
            values = [_value(row, column) for row in rows]
            bad = [v for v in values if v is None or (isinstance(v, str) and not v.strip())]
            return not bad, len(bad), "error"

        if kind == "expect_column_values_to_be_unique":
            values = [str(_value(row, column)) for row in rows]
            return len(values) == len(set(values)), len(values) - len(set(values)), "error"

        if kind == "expect_column_values_to_be_in_set":
            allowed = set(kwargs.get("value_set", []))
            bad = [v for v in (_value(row, column) for row in rows) if v not in allowed]
            return not bad, len(bad), "error"

        if kind == "expect_column_values_to_match_regex":
            pattern = re.compile(kwargs["regex"])
            bad = [
                v
                for v in (_value(row, column) for row in rows)
                if v is not None and not pattern.search(str(v))
            ]
            return not bad, len(bad), "error"

        if kind == "expect_column_values_to_be_between":
            low, high = kwargs.get("min_value"), kwargs.get("max_value")
            bad = []
            for row in rows:
                value = _comparable(_value(row, column))
                if value is None:
                    continue
                if low is not None and value < _comparable(low):
                    bad.append(value)
                if high is not None and value > _comparable(high):
                    bad.append(value)
            return not bad, len(bad), "error"

        if kind == "expect_column_pair_values_A_to_be_greater_than_B":
            bad = []
            col_a, col_b = spec.column_a or "", spec.column_b or ""
            for row in rows:
                a, b = _comparable(_value(row, col_a)), _comparable(_value(row, col_b))
                if a is None or b is None:
                    continue
                if not (a > b if kwargs.get("or_equal", False) is False else a >= b):
                    bad.append((a, b))
            return not bad, len(bad), "error"

        if kind == "expect_schedule_no_overlap":
            # Custom semantic expectation: events must not overlap within a source.
            ordered = sorted(rows, key=lambda r: str(_value(r, "start")))
            bad = 0
            for previous, current in zip(ordered, ordered[1:]):
                if _comparable(_value(previous, "end")) > _comparable(_value(current, "start")):
                    bad += 1
            return bad == 0, bad, "warning"

        raise ValueError(f"unsupported expectation type: {kind}")
