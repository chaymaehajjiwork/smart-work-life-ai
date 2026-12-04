"""Data/model drift monitoring with Evidently-compatible reporting.

Core statistics (PSI, KS, Jensen-Shannon, z-shift) are implemented deterministically so
CI and offline deployments work without heavyweight dependencies. When Evidently is
installed, ``export_evidently_report`` produces an interactive HTML report for the same
reference/current datasets.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from pydantic import Field

from src.domain import StrictModel

EPS = 1e-9


class FeatureDrift(StrictModel):
    feature: str
    psi: float
    ks_statistic: float
    jensen_shannon: float
    mean_reference: float
    mean_current: float
    std_reference: float
    z_shift: float
    drifted: bool


class DriftReport(StrictModel):
    reference_rows: int
    current_rows: int
    features: list[FeatureDrift]
    overall_drifted: bool
    max_psi: float
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    thresholds: dict[str, float] = Field(default_factory=dict)
    evidently_artifact: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _psi(reference: np.ndarray, current: np.ndarray, bins: np.ndarray) -> float:
    ref_counts, _ = np.histogram(reference, bins=bins)
    cur_counts, _ = np.histogram(current, bins=bins)
    ref_p = (ref_counts + EPS) / (ref_counts.sum() + EPS * len(ref_counts))
    cur_p = (cur_counts + EPS) / (cur_counts.sum() + EPS * len(cur_counts))
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def _ks(reference: np.ndarray, current: np.ndarray) -> float:
    both = np.sort(np.concatenate([reference, current]))
    if both.size == 0:
        return 0.0
    ref_cdf = np.searchsorted(np.sort(reference), both, side="right") / max(1, reference.size)
    cur_cdf = np.searchsorted(np.sort(current), both, side="right") / max(1, current.size)
    return float(np.max(np.abs(ref_cdf - cur_cdf)))


def _jensen_shannon(reference: np.ndarray, current: np.ndarray, bins: np.ndarray) -> float:
    ref_counts, _ = np.histogram(reference, bins=bins)
    cur_counts, _ = np.histogram(current, bins=bins)
    p = (ref_counts + EPS) / (ref_counts.sum() + EPS * len(ref_counts))
    q = (cur_counts + EPS) / (cur_counts.sum() + EPS * len(cur_counts))
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sum(a * np.log(a / b)))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


class DriftMonitor:
    """Fits reference distributions and evaluates drift on incoming feature batches."""

    def __init__(
        self,
        psi_threshold: float = 0.2,
        ks_threshold: float = 0.15,
        js_threshold: float = 0.1,
        z_threshold: float = 3.0,
        bins: int = 10,
    ) -> None:
        self.thresholds = {
            "psi": psi_threshold,
            "ks": ks_threshold,
            "jensen_shannon": js_threshold,
            "z_shift": z_threshold,
        }
        self.bins = bins
        self._reference: dict[str, np.ndarray] = {}
        self._edges: dict[str, np.ndarray] = {}

    def fit(self, rows: Iterable[Mapping[str, float]]) -> DriftMonitor:
        materialised = [dict(row) for row in rows]
        if not materialised:
            raise ValueError("reference dataset must not be empty")
        columns = set(materialised[0])
        for column in columns:
            values = np.array([float(row.get(column, 0.0)) for row in materialised], dtype=float)
            self._reference[column] = values
            quantiles = np.linspace(0, 100, self.bins + 1)
            edges = np.unique(np.percentile(values, quantiles))
            if edges.size < 2:
                edges = np.array([values.min() - 1.0, values.max() + 1.0])
            self._edges[column] = edges
        return self

    def evaluate(self, rows: Iterable[Mapping[str, float]], artifact_path: str | None = None) -> DriftReport:
        if not self._reference:
            raise RuntimeError("DriftMonitor.fit() must be called before evaluate()")
        current_rows = [dict(row) for row in rows]
        if not current_rows:
            raise ValueError("current dataset must not be empty")
        results: list[FeatureDrift] = []
        for column, reference in self._reference.items():
            current = np.array([float(row.get(column, 0.0)) for row in current_rows], dtype=float)
            edges = self._edges[column]
            psi = _psi(reference, current, edges)
            ks = _ks(reference, current)
            js = _jensen_shannon(reference, current, edges)
            ref_mean = float(np.mean(reference))
            cur_mean = float(np.mean(current))
            ref_std = float(np.std(reference))
            z_shift = abs(cur_mean - ref_mean) / ref_std if ref_std > EPS else 0.0
            drifted = (
                psi > self.thresholds["psi"]
                or ks > self.thresholds["ks"]
                or js > self.thresholds["jensen_shannon"]
                or z_shift > self.thresholds["z_shift"]
            )
            results.append(
                FeatureDrift(
                    feature=column,
                    psi=round(psi, 6),
                    ks_statistic=round(ks, 6),
                    jensen_shannon=round(js, 6),
                    mean_reference=round(ref_mean, 4),
                    mean_current=round(cur_mean, 4),
                    std_reference=round(ref_std, 4),
                    z_shift=round(z_shift, 4),
                    drifted=drifted,
                )
            )
        report = DriftReport(
            reference_rows=len(next(iter(self._reference.values()))),
            current_rows=len(current_rows),
            features=results,
            overall_drifted=any(item.drifted for item in results),
            max_psi=round(max(item.psi for item in results), 6),
            thresholds=self.thresholds,
        )
        if artifact_path:
            report.evidently_artifact = self.export_evidently_report(
                [dict(row) for row in current_rows], artifact_path
            )
        return report

    def export_evidently_report(
        self, current_rows: list[dict[str, float]], artifact_path: str
    ) -> str | None:
        """Optional Evidently AI HTML artifact; returns None if Evidently is absent."""
        try:
            from evidently import ColumnMapping  # type: ignore[import-not-found]
            from evidently.report import Report  # type: ignore[import-not-found]
            from evidently.metrics import DataDriftTable  # type: ignore[import-not-found]
        except ImportError:
            return None
        import pandas as pd  # Evidently requires pandas  # type: ignore[import-not-found]

        # Reconstruct reference rows column-wise from fitted arrays.
        length = len(next(iter(self._reference.values())))
        reference_df = pd.DataFrame(
            {column: values[:length] for column, values in self._reference.items()}
        )
        report = Report(metrics=[DataDriftTable()])
        report.run(
            reference_data=reference_df,
            current_data=pd.DataFrame(current_rows),
            column_mapping=ColumnMapping(),
        )
        path = Path(artifact_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        report.save_html(str(path))
        return str(path)
