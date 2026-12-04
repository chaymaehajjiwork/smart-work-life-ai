"""Per-operation energy and carbon accounting.

Uses CodeCarbon when it is installed and enabled; otherwise falls back to an explicit,
documented CPU-time x TDP model. Both paths are labelled in the emitted record so that
audits can distinguish measurements from estimates.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.config import Settings, get_settings
from src.domain import CarbonRecord
from src.observability import get_logger, log_event

logger = get_logger(__name__)


@dataclass
class CarbonTrackingContext:
    """Accumulator handed to the caller while an operation is running."""

    operation: str
    node: str
    run_id: str
    started_at: float
    cpu_started_at: float
    tracker: Any | None = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "elapsed_s": round(time.perf_counter() - self.started_at, 6),
            "cpu_s": round(time.process_time() - self.cpu_started_at, 6),
        }


class CarbonTracker:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.records: list[CarbonRecord] = []
        self._codecarbon_available = False
        if self.settings.carbon_provider in {"auto", "codecarbon"}:
            try:
                output_dir = Path(self.settings.lineage_path).parent
                output_dir.mkdir(parents=True, exist_ok=True)
                from codecarbon import EmissionsTracker  # type: ignore[import-not-found]

                self._codecarbon_class = EmissionsTracker
                self._codecarbon_kwargs = {
                    "output_dir": str(output_dir),
                    "save_to_file": False,
                    "log_level": "ERROR",
                    "measure_power_secs": 1,
                }
                self._codecarbon_available = True
            except Exception as exc:
                log_event(logger, "codecarbon.unavailable", level=logging.WARNING, error=str(exc))

    @property
    def backend(self) -> str:
        return "codecarbon" if self._codecarbon_available else "cpu_model"

    @contextmanager
    def track(self, operation: str, node: str, run_id: str) -> Iterator[CarbonTrackingContext]:
        tracker = None
        if self._codecarbon_available:
            try:
                tracker = self._codecarbon_class(**self._codecarbon_kwargs)
                tracker.start()
            except Exception as exc:  # pragma: no cover - third-party failure isolation
                log_event(logger, "codecarbon.start_failure", level=logging.WARNING, error=str(exc))
                tracker = None
        context = CarbonTrackingContext(
            operation=operation,
            node=node,
            run_id=run_id,
            started_at=time.perf_counter(),
            cpu_started_at=time.process_time(),
            tracker=tracker,
        )
        try:
            yield context
        finally:
            duration = max(0.0, time.perf_counter() - context.started_at)
            cpu_time = max(0.0, time.process_time() - context.cpu_started_at)
            emissions_kg: float | None = None
            energy_kwh: float | None = None
            if tracker is not None:
                try:
                    emissions_kg = float(tracker.stop())
                    raw_energy = getattr(tracker, "total_energy_consumption", None)
                    if raw_energy is not None:
                        energy_kwh = float(raw_energy)
                except Exception as exc:  # pragma: no cover
                    log_event(logger, "codecarbon.stop_failure", level=logging.WARNING, error=str(exc))
            source: str
            if emissions_kg is not None:
                source = "codecarbon"
                if energy_kwh is None:
                    energy_kwh = emissions_kg / (self.settings.carbon_grid_intensity_g_per_kwh / 1000.0)
                emissions_g = emissions_kg * 1000.0
            else:
                source = "cpu_model"
                # Upper-bound estimate: CPU seconds at full package TDP. Real measurements
                # are used whenever CodeCarbon is available.
                energy_kwh = cpu_time * self.settings.carbon_tdp_w / 3_600_000.0
                emissions_g = energy_kwh * self.settings.carbon_grid_intensity_g_per_kwh
            record = CarbonRecord(
                operation=operation,
                node=node,
                run_id=run_id,
                duration_s=round(duration, 6),
                cpu_time_s=round(cpu_time, 6),
                energy_kwh=round(energy_kwh, 9),
                emissions_gco2eq=round(emissions_g, 6),
                source=source,  # type: ignore[arg-type]
                model=None if source == "codecarbon" else f"cpu-{self.settings.carbon_tdp_w:.0f}W",
                recorded_at=datetime.now(timezone.utc),
            )
            self.records.append(record)
            log_event(
                logger,
                "carbon.recorded",
                operation=operation,
                node=node,
                run_id=run_id,
                gco2eq=record.emissions_gco2eq,
                source=source,
            )

    def totals(self, run_id: str | None = None) -> dict[str, float]:
        selected = [record for record in self.records if run_id is None or record.run_id == run_id]
        return {
            "records": float(len(selected)),
            "duration_s": round(sum(r.duration_s for r in selected), 6),
            "energy_kwh": round(sum(r.energy_kwh for r in selected), 9),
            "emissions_gco2eq": round(sum(r.emissions_gco2eq for r in selected), 6),
        }

    def for_run(self, run_id: str) -> list[CarbonRecord]:
        return [record for record in self.records if record.run_id == run_id]
