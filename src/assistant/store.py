"""Thread-safe, atomic JSON store for the assistant's sheet, agenda and alarms.

The store is deliberately local-first: one file, one write lock, one atomic replace.
No raw user message is ever written here -- only scrubbed, typed drafts promoted by the
planner. A corrupted file is quarantined and replaced by an empty state rather than
silently dropping writes or leaking partial data.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Literal

from pydantic import ValidationError

from src.assistant.models import AssistantState, CalendarEntry, Reminder, TaskItem
from src.observability import get_logger, log_event

logger = get_logger(__name__)

TaskStatus = Literal["todo", "doing", "done"]


def new_id(prefix: str) -> str:
    """Short, collision-resistant identifier with a readable prefix."""
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


class AssistantStore:
    """Atomic JSON-backed state for tasks, calendar entries and reminders."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Persistence primitives
    # ------------------------------------------------------------------

    def _empty(self) -> AssistantState:
        return AssistantState(tasks=[], calendar=[], reminders=[])

    def _load(self) -> AssistantState:
        if not self.path.exists():
            return self._empty()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return AssistantState.model_validate(raw)
        except (json.JSONDecodeError, OSError, ValidationError) as exc:
            quarantine = self.path.with_name(f"{self.path.name}.corrupt-{uuid.uuid4().hex[:8]}")
            try:
                self.path.replace(quarantine)
            except OSError:
                pass
            log_event(logger, "assistant.store_quarantined", detail=str(exc)[:300], backup=str(quarantine))
            return self._empty()

    def _save(self, state: AssistantState) -> None:
        tmp = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(
            json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def snapshot(self) -> AssistantState:
        with self._lock:
            return self._load()

    def commit(
        self,
        *,
        tasks: Iterable[TaskItem] = (),
        calendar: Iterable[CalendarEntry] = (),
        reminders: Iterable[Reminder] = (),
    ) -> AssistantState:
        """Append a whole assistant plan in a single atomic write."""
        with self._lock:
            state = self._load()
            state.tasks.extend(tasks)
            state.calendar.extend(calendar)
            state.reminders.extend(reminders)
            self._save(state)
            return state

    def set_task_status(self, task_id: str, status: TaskStatus) -> TaskItem | None:
        with self._lock:
            state = self._load()
            for task in state.tasks:
                if task.id == task_id:
                    task.status = status
                    self._save(state)
                    return task
            return None

    def acknowledge_reminder(self, reminder_id: str) -> Reminder | None:
        with self._lock:
            state = self._load()
            for reminder in state.reminders:
                if reminder.id == reminder_id:
                    reminder.fired = True
                    self._save(state)
                    return reminder
            return None

    def due_reminders(
        self,
        now: datetime | None = None,
        window_minutes: int = 60,
    ) -> list[Reminder]:
        """Reminders due now or within the next window (for UI polling)."""
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is not None:
            current = current.replace(tzinfo=None)
        horizon = current + timedelta(minutes=window_minutes)
        with self._lock:
            state = self._load()
            return [
                reminder
                for reminder in state.reminders
                if not reminder.fired and current <= reminder.trigger_at <= horizon
            ]

    def clear(self) -> AssistantState:
        with self._lock:
            state = self._empty()
            self._save(state)
            return state
