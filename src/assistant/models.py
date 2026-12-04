"""Strict contracts for the natural-language organisation assistant.

Everything the LLM returns is validated here before any tool can persist it. Draft models
use text hints for times so the model never has to invent an ISO timestamp; deterministic
parsers convert those hints against the caller's reference date.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field, field_validator, model_validator

from src.domain import EventCategory, StrictModel


class TaskDraft(StrictModel):
    title: str = Field(min_length=1, max_length=200)
    duration_minutes: float = Field(default=30.0, ge=5, le=480)
    due_text: str | None = Field(default=None, max_length=64)
    priority: int = Field(default=3, ge=1, le=5)
    notes: str = Field(default="", max_length=1000)


class CalendarDraft(StrictModel):
    task_index: int = Field(ge=0, le=49)
    start_text: str | None = Field(default=None, max_length=64)
    duration_minutes: float | None = Field(default=None, ge=5, le=480)
    category: EventCategory = "focus"


class ReminderDraft(StrictModel):
    task_index: int = Field(ge=0, le=49)
    minutes_before: int = Field(default=10, ge=0, le=1440)
    label: str | None = Field(default=None, max_length=200)


class TableDraft(StrictModel):
    """A model-designed table: tab name, headers and rows aligned to those headers."""

    name: str = Field(min_length=1, max_length=64)
    columns: list[str] = Field(min_length=1, max_length=12)
    rows: list[list[str]] = Field(default_factory=list, max_length=30)

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        cleaned = " ".join(str(value).split()).strip()
        if not cleaned:
            raise ValueError("table name must not be empty")
        return cleaned[:64]

    @field_validator("columns")
    @classmethod
    def _clean_columns(cls, values: list[str]) -> list[str]:
        cleaned = [" ".join(str(value).split()).strip()[:64] for value in values]
        if not cleaned or any(not column for column in cleaned):
            raise ValueError("table columns must not be empty")
        return cleaned

    @field_validator("rows")
    @classmethod
    def _clean_rows(cls, values: list[list[str]]) -> list[list[str]]:
        rows: list[list[str]] = []
        for row in values:
            if len(row) > 12:
                raise ValueError("a table row cannot contain more than 12 cells")
            rows.append([" ".join(str(cell).split()).strip()[:200] for cell in row])
        return rows

    @model_validator(mode="after")
    def _align_rows(self) -> "TableDraft":
        width = len(self.columns)
        rows = [(list(row) + [""] * width)[:width] for row in self.rows]
        object.__setattr__(self, "rows", rows)
        return self


class AssistantPlan(StrictModel):
    """The only shape accepted from the LLM."""

    message: str = Field(min_length=1, max_length=1000)
    action: Literal["create", "clear"] = "create"
    tasks: list[TaskDraft] = Field(default_factory=list, max_length=50)
    calendar: list[CalendarDraft] = Field(default_factory=list, max_length=50)
    reminders: list[ReminderDraft] = Field(default_factory=list, max_length=50)
    tables: list[TableDraft] = Field(default_factory=list, max_length=6)


class TaskItem(StrictModel):
    id: str
    title: str
    duration_minutes: float
    due_at: datetime | None = None
    priority: int
    status: Literal["todo", "doing", "done"] = "todo"
    notes: str = ""
    source: str = "assistant"
    created_at: datetime


class CalendarEntry(StrictModel):
    id: str
    task_id: str
    title: str
    start: datetime
    end: datetime
    category: EventCategory
    source: str = "assistant"


class Reminder(StrictModel):
    id: str
    task_id: str
    trigger_at: datetime
    label: str
    channel: Literal["browser", "in_app"] = "browser"
    fired: bool = False
    created_at: datetime


class AssistantState(StrictModel):
    tasks: list[TaskItem]
    calendar: list[CalendarEntry]
    reminders: list[Reminder]
