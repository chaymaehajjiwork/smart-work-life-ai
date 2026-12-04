"""Natural-language planner for the personal organisation assistant.

Two backends produce the same strict ``AssistantPlan`` contract:

* ``OllamaJSONClient`` calls a local Ollama/vLLM endpoint and validates the completion.
* A deterministic French/English rule planner keeps the demo fully offline.

Both paths receive ONLY scrubbed text, and every free-text field they emit is scrubbed
again before it can reach the store. Times are expressed as hints (``14h``, ``demain``)
that are resolved against the caller's reference time -- the model never invents an ISO
timestamp it cannot justify.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, time as clock_time, timedelta
from typing import Any, Literal

from src.agent.llm import LLMClient, LLMOutputError, OllamaJSONClient
from src.assistant.models import AssistantPlan, CalendarDraft, ReminderDraft, TaskDraft
from src.config import Settings, get_settings
from src.governance.pii_scrubber import PIIGate, PIIScrubber
from src.observability import get_logger, log_event

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Deterministic parsing helpers (also used when applying an LLM plan)
# ---------------------------------------------------------------------------

_DAY_RE = re.compile(
    r"\b(demain|apr[eè]s-demain|aujourd'?hui|ce soir|lundi|mardi|mercredi|jeudi|"
    r"vendredi|samedi|dimanche|tomorrow|today|tonight)\b",
    re.IGNORECASE,
)
_WEEKDAYS = {
    "lundi": 0,
    "mardi": 1,
    "mercredi": 2,
    "jeudi": 3,
    "vendredi": 4,
    "samedi": 5,
    "dimanche": 6,
}
_TIME_PATTERNS = (
    re.compile(r"(?<!\d)(\d{1,2})\s*[hH]\s*(\d{1,2})?\b"),
    re.compile(r"(?<!\d)(\d{1,2})\s*:\s*(\d{2})\b"),
    re.compile(r"\b(?:à|a|at)\s+(\d{1,2})\b", re.IGNORECASE),
)
_ISO_RE = re.compile(r"(\d{4}-\d{2}-\d{2})(?:[T ](\d{1,2})[h:](\d{2})?)?")
_EXPLICIT_DURATION_RE = re.compile(
    r"\b(?:pendant|dur[eé]e|duree|for|during)\s+(\d+(?:[.,]\d+)?)\s*"
    r"(heures?|h|minutes?|min)\b",
    re.IGNORECASE,
)
_COMPACT_DURATION_RE = re.compile(
    r"(?<!\d)(\d{1,2})\s*[hH]\s*(\d{1,2})?\s*(?:min)?\b|(?<!\d)(\d{1,3})\s*(?:minutes?|min)\b",
    re.IGNORECASE,
)
_ALARM_KEYWORD_RE = re.compile(
    r"\b(?:me\s+rappeler|rappelle[- ]moi|alarme|alerte|"
    r"rappel(?:er|le)?(?:[- ]moi)?|reminder)\b",
    re.IGNORECASE,
)
_ALARM_LEAD_RE = re.compile(
    r"\b(\d{1,4})\s*(minutes?|min|heures?|h)\s*(avant|before)\b", re.IGNORECASE
)
_SEGMENT_RE = re.compile(
    r"\s*(?:;|,|\n|\r|\bpuis\b|\bensuite\b|\bapr[eè]s ca\b|\bet\b|\band then\b|\bthen\b)\s*",
    re.IGNORECASE,
)
_PREFIX_RE = re.compile(
    r"^\s*(?:je\s+(?:veux|vais|dois|souhaite|aimerais|pr[eé]vois|prevois|doit)"
    r"|il\s+faut|on\s+(?:doit|va)|please|i\s+(?:need|want|have)\s+to|need\s+to)\s+",
    re.IGNORECASE,
)
# Destructive intents are routed to a deterministic guard: a small model can understand
# "supprimer les lignes" but still emit an empty plan that the generic validator rejects.
_CLEAR_VERB_RE = re.compile(
    r"\b(?:supprim\w*|effac\w*|vid\w*|clear\w*|delet\w*|remov\w*|purge\w*|nettoy\w*)\b",
    re.IGNORECASE,
)
_CLEAR_TARGET_RE = re.compile(
    r"\b(?:lignes?|taches?|feuille|sheet|agenda|calendrier|evenements?|"
    r"tous|toutes?|tout|rows?|tasks?|events?|all)\b",
    re.IGNORECASE,
)


def _naive(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now()
    return value.replace(tzinfo=None) if value.tzinfo is not None else value


def _unit_minutes(unit: str) -> float:
    return 60.0 if unit.lower().startswith(("h", "heure")) else 1.0


def extract_duration(text: str) -> tuple[float | None, str]:
    """Return (minutes, text without the duration phrase)."""
    if not text:
        return None, ""
    cleaned = text
    minutes: float | None = None

    match = _EXPLICIT_DURATION_RE.search(cleaned)
    if match:
        minutes = float(match.group(1).replace(",", ".")) * _unit_minutes(match.group(2))
        cleaned = cleaned[: match.start()] + " " + cleaned[match.end() :]
    else:
        # A compact ``1h30`` / ``90 min`` is a duration unless introduced by a
        # time preposition ("à 14h"), which is handled by _parse_when.
        for found in list(_COMPACT_DURATION_RE.finditer(cleaned)):
            preceding = cleaned[max(0, found.start() - 4) : found.start()].lower()
            if re.search(r"(à|a|at)\s*$", preceding):
                continue
            if found.group(1) is not None:
                minutes = int(found.group(1)) * 60.0 + (int(found.group(2) or 0))
            else:
                minutes = float(found.group(3))
            cleaned = cleaned[: found.start()] + " " + cleaned[found.end() :]
            break

    if minutes is not None:
        minutes = min(480.0, max(5.0, minutes))
    return minutes, re.sub(r"\s+", " ", cleaned).strip(" ,;:-")


def _target_date(word: str, base: datetime) -> datetime:
    low = word.lower()
    if low in {"demain", "tomorrow"}:
        return base + timedelta(days=1)
    if low in {"après-demain", "apres-demain"}:
        return base + timedelta(days=2)
    if low in {"lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"}:
        delta = (_WEEKDAYS[low] - base.weekday()) % 7
        return base + timedelta(days=delta)
    return base


def parse_when(text: str | None, reference: datetime | None = None) -> tuple[datetime | None, str]:
    """Resolve a French/English time hint; return (datetime|None, cleaned text)."""
    if not text:
        return None, ""
    base = _naive(reference)
    cleaned = str(text)
    iso = _ISO_RE.search(cleaned)
    day = _DAY_RE.search(cleaned)

    hour: int | None = None
    minute = 0
    if iso:
        try:
            hour = int(iso.group(2))
            minute = int(iso.group(3) or 0)
        except (TypeError, ValueError):
            hour = None
        target = datetime(int(iso.group(1)[:4]), int(iso.group(1)[5:7]), int(iso.group(1)[8:10]))
    elif day is not None:
        target = _target_date(day.group(1), base)
        if "soir" in day.group(1).lower() or "tonight" in day.group(1).lower():
            hour = 19
    else:
        target = base

    if hour is None:
        for pattern in _TIME_PATTERNS:
            found = pattern.search(cleaned)
            if not found:
                continue
            hour = int(found.group(1))
            minute = int(found.group(2) or 0)
            cleaned = cleaned[: found.start()] + " " + cleaned[found.end() :]
            break

    if hour is None:
        return None, re.sub(r"\s+", " ", cleaned).strip(" ,;:-")

    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        return None, cleaned
    if iso:
        cleaned = cleaned[: iso.start()] + " " + cleaned[iso.end() :]
    if day is not None and not iso:
        cleaned = cleaned[: day.start()] + " " + cleaned[day.end() :]
    return datetime.combine(target.date(), clock_time(hour, minute)), re.sub(
        r"\s+", " ", cleaned
    ).strip(" ,;:-")


def _category(text: str) -> str:
    low = text.lower()
    if any(word in low for word in ("réunion", "reunion", "meeting", "appel", "call", "client")):
        return "meeting"
    if any(word in low for word in ("pause", "café", "cafe", "déjeuner", "dejeuner", "lunch", "break")):
        return "break"
    if any(word in low for word in ("trajet", "déplacement", "deplacement", "train", "travel")):
        return "travel"
    return "focus"


def _clean_title(text: str) -> str:
    cleaned = _PREFIX_RE.sub("", text)
    cleaned = _ALARM_KEYWORD_RE.sub(" ", cleaned)
    cleaned = _ALARM_LEAD_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\b(?:avant|before)\b", " ", cleaned, flags=re.IGNORECASE)
    # Remove dangling fragments left after time/alarm phrases are extracted.
    cleaned = re.sub(
        r"\s+(?:avec|with)\s+(?:une|un|an|a|le|la|the)\s*$",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\s+(?:à|a|at|de|of|pour|for|d|l)\s*$", " ", cleaned, flags=re.IGNORECASE
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:.-")
    return cleaned[:200]


def _normalize_intent(text: str) -> str:
    """Strip accents so French variants match the same destructive-intent patterns."""
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", text.lower())
        if not unicodedata.combining(char)
    )


def _is_clear_intent(text: str) -> bool:
    """True for "vider/supprimer toutes les lignes/tâches" style requests."""
    normalized = _normalize_intent(text)
    return bool(_CLEAR_VERB_RE.search(normalized) and _CLEAR_TARGET_RE.search(normalized))


def _clear_plan(language: str) -> AssistantPlan:
    message = (
        "J’ai vidé la feuille, supprimé les tâches et les créneaux de l’assistant, "
        "et synchronisé Google."
        if language == "fr"
        else "Cleared the sheet and removed the assistant tasks and agenda slots."
    )
    return AssistantPlan(
        message=message, action="clear", tasks=[], calendar=[], reminders=[], tables=[]
    )


def _rule_plan(text: str, reference: datetime | None, language: str) -> AssistantPlan:
    """Deterministic French/English planner used when no LLM endpoint is available."""
    base = _naive(reference)
    segments = [part for part in _SEGMENT_RE.split(text) if len(part.strip()) >= 3]
    if not segments:
        segments = [text]

    tasks: list[TaskDraft] = []
    calendar: list[CalendarDraft] = []
    reminders: list[ReminderDraft] = []
    cursor = base

    for segment in segments:
        duration, remainder = extract_duration(segment)
        start, remainder = parse_when(remainder or segment, base)
        lead = _ALARM_LEAD_RE.search(segment)
        has_alarm = bool(_ALARM_KEYWORD_RE.search(segment) or lead)
        minutes_before = None
        if lead:
            minutes_before = int(lead.group(1)) * (
                60 if _unit_minutes(lead.group(2)) == 60 else 1
            )
        minutes_before = min(1440, max(0, minutes_before if minutes_before is not None else 10))

        cleaned_title = _clean_title(remainder)
        # A trailing fragment such as "et me rappeler 15 min avant" is not a new
        # task: it refines the alarm of the task just created.
        if len(cleaned_title.strip()) < 4 and has_alarm and tasks:
            reminders.append(
                ReminderDraft(
                    task_index=len(tasks) - 1,
                    minutes_before=minutes_before,
                    label=f"Rappel : {tasks[-1].title}",
                )
            )
            continue
        title = cleaned_title or "Tâche"
        priority = 1 if re.search(r"\b(urgent|prioritaire|urgent[eé]e|critical)\b", segment, re.I) else 3
        index = len(tasks)
        tasks.append(
            TaskDraft(
                title=title,
                duration_minutes=duration if duration is not None else 30.0,
                due_text=start.isoformat() if start else None,
                priority=priority,
                notes="",
            )
        )

        if start is None:
            start = cursor
        elif start < base:
            start = base
        if start < cursor:
            start = cursor
        end = start + timedelta(minutes=tasks[-1].duration_minutes)
        cursor = end
        calendar.append(
            CalendarDraft(
                task_index=index,
                start_text=start.isoformat(),
                duration_minutes=tasks[-1].duration_minutes,
                category=_category(segment),  # type: ignore[arg-type]
            )
        )
        if has_alarm:
            reminders.append(
                ReminderDraft(
                    task_index=index,
                    minutes_before=minutes_before,
                    label=f"Rappel : {title}",
                )
            )

    if language == "fr":
        answer = (
            f"J’ai organisé {len(tasks)} tâche(s) dans la feuille, "
            f"{len(calendar)} créneau(x) dans l’agenda et "
            f"{len(reminders)} alarme(s)."
        )
    else:
        answer = (
            f"Organised {len(tasks)} task(s) in the sheet, {len(calendar)} agenda slot(s) "
            f"and {len(reminders)} reminder(s)."
        )
    return AssistantPlan(
        message=answer,
        action="create",
        tasks=tasks,
        calendar=calendar,
        reminders=reminders,
        tables=[],
    )


_SYSTEM_PROMPT = """You are a personal organisation assistant. You receive ONE scrubbed
user message and a reference time. Return ONLY JSON matching the supplied schema.

Rules:
- Set `action` to "clear" ONLY when the user asks to delete, erase, empty, remove or clear
  existing tasks, rows, tables, agenda slots or events. For a clear action, return empty
  arrays for tasks/calendar/reminders/tables and a short confirmation; do NOT create anything.
- Set `action` to "create" for every other request (new tasks, planning, reminders, tables).
- NEVER refuse and NEVER write meta-commentary, apologies or explanations in `message`.
  The surrounding app, not you, performs any later write to a calendar or spreadsheet.
- Tokens such as `[PII_PERSON_187a66ece6]` are pseudonyms emitted by the privacy layer.
  Keep them verbatim; they are ordinary labels, not inaccessible people or systems.
- Split the request into concrete tasks. Never invent names, emails or other PII.
- `due_text` and `start_text` are short human hints such as "14h", "demain 9h",
  "2026-11-28T10:00". Never invent a precise ISO timestamp without evidence.
- `duration_minutes` must be between 5 and 480; use the stated duration exactly
  ("90 min" -> 90, "1h30" -> 90) and default to 30 only when no duration is given.
- `task_index` is a zero-based index into the tasks array. If you emit a `calendar` or
  `reminder` entry, you MUST emit a corresponding task at that index. Never emit an
  agenda slot or reminder without its task.
- Add a `calendar` entry whenever the request gives an explicit time and duration:
  set `task_index`, `start_text` (the same hint as the task's `due_text`) and
  `duration_minutes`. Never leave the agenda empty when such a time is present.
- Add a `reminder` for every explicit alarm/rappel; `minutes_before` defaults to 10.
- Decide the `tables` structure yourself from the context. Use it when the user asks for a
  table, grid, inventory, comparison, dashboard or structured records. Infer a short
  `name`, 1-12 descriptive `columns`, and up to 30 `rows` whose cells align with those
  columns. Empty `rows` are valid when only the structure is requested. Emit several
  `tables` entries for several independent views (maximum 6). Leave `tables` empty for a
  plain task-only request. Never put names, emails or other PII in names/columns/rows.
- `message` is a short confirmation in the user's language and must mention what was
  actually created (task, agenda slot, reminder, table) or cleared.
- Use the same language as the user for titles and messages.
"""


def _ensure_calendar(plan: AssistantPlan, reference: datetime) -> tuple[AssistantPlan, bool]:
    """Never drop an explicit time: derive the agenda slot if the model omitted it."""

    if plan.action == "clear":
        return plan, False
    covered = {entry.task_index for entry in plan.calendar}
    additions: list[CalendarDraft] = []
    for index, task in enumerate(plan.tasks):
        if index in covered or not task.due_text:
            continue
        when, _ = parse_when(task.due_text, reference)
        if when is None:
            continue
        additions.append(
            CalendarDraft(
                task_index=index,
                start_text=task.due_text,
                duration_minutes=task.duration_minutes,
                category=_category(task.title),  # type: ignore[arg-type]
            )
        )
    if not additions:
        return plan, False
    entries = [*plan.calendar, *additions][:50]
    return plan.model_copy(update={"calendar": entries}), True


@dataclass(frozen=True)
class PlanResult:
    plan: AssistantPlan
    mode: Literal["ollama", "rules"]
    warnings: list[str]
    pii_masked: int


class AssistantPlanner:
    """Produce a validated plan from scrubbed text, with an offline fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        scrubber: PIIScrubber | None = None,
        pii_gate: PIIGate | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.scrubber = scrubber or PIIScrubber(settings=self.settings)
        self.gate = pii_gate or PIIGate(self.scrubber)
        self.llm = llm or OllamaJSONClient(self.settings)

    def _scrub_plan(self, plan: AssistantPlan) -> tuple[AssistantPlan, int]:
        data: dict[str, Any] = plan.model_dump()
        masked = 0

        def clean(value: str | None, limit: int | None = None) -> str | None:
            nonlocal masked
            if not value:
                return value
            result = self.scrubber.scrub_text(value)
            self.gate.assert_clean(result)
            masked += len(result.detections)
            return result.text[:limit] if limit else result.text

        data["message"] = clean(data["message"], 1000) or plan.message
        for task in data["tasks"]:
            for field, limit in (("title", 200), ("notes", 1000), ("due_text", 64)):
                if task.get(field):
                    task[field] = clean(task[field], limit)
        for entry in data["calendar"]:
            if entry.get("start_text"):
                entry["start_text"] = clean(entry["start_text"], 64)
        for reminder in data["reminders"]:
            if reminder.get("label"):
                reminder["label"] = clean(reminder["label"], 200)
        for table in data["tables"]:
            if table.get("name"):
                table["name"] = clean(table["name"], 64)
            table["columns"] = [clean(column, 64) or "" for column in table["columns"]]
            table["rows"] = [
                [clean(cell, 200) or "" for cell in row] for row in table["rows"]
            ]
        return AssistantPlan.model_validate(data), masked

    def organize(
        self,
        message: str,
        reference_time: datetime | None = None,
        language: str = "fr",
    ) -> PlanResult:
        scrubbed = self.scrubber.scrub_text(message)
        self.gate.assert_clean(scrubbed)
        reference = _naive(reference_time)
        mode = self.settings.llm_mode
        warnings: list[str] = []

        if scrubbed.changed:
            warnings.append(f"{len(scrubbed.detections)} donnée(s) personnelle(s) masquée(s) avant traitement.")

        if _is_clear_intent(scrubbed.text):
            # Destructive intents must never be mistaken for new tasks. A deterministic
            # guard runs before the LLM so "supprimes toutes les lignes" cannot be
            # reinterpreted as work to schedule.
            plan = _clear_plan(language)
            safe_plan, output_masked = self._scrub_plan(plan)
            warnings.append(
                "Intention de suppression détectée : aucune tâche créée."
                if language == "fr"
                else "Delete intent detected: no task created."
            )
            if output_masked:
                warnings.append(f"{output_masked} donnée(s) masquée(s) dans la réponse du modèle.")
            return PlanResult(
                plan=safe_plan,
                mode="rules",
                warnings=warnings,
                pii_masked=len(scrubbed.detections) + output_masked,
            )

        plan: AssistantPlan | None = None
        if mode in {"auto", "ollama"}:
            user = (
                f"Language: {language}\n"
                f"Reference time: {reference.isoformat()}\n"
                f"Scrubbed request: {scrubbed.text}"
            )
            try:
                import asyncio

                plan = asyncio.run(
                    self.llm.complete_json(AssistantPlan, _SYSTEM_PROMPT, user, retries=1)
                )
            except Exception as exc:  # network, schema or timeout: degrade explicitly
                detail = f"{type(exc).__name__}: {exc}"
                if mode == "ollama":
                    raise LLMOutputError(f"LLM indisponible en mode obligatoire : {detail}") from exc
                warnings.append(f"LLM indisponible, repli sur les règles déterministes ({detail[:160]}).")
                log_event(logger, "assistant.llm_fallback", detail=detail[:300])
        else:
            warnings.append("Mode règles : LLM non consulté.")

        if plan is None:
            plan = _rule_plan(scrubbed.text, reference, language)
        elif _is_refusal(plan.message):
            # A schema-valid refusal is still unusable: never echo it to the user.
            plan = _rule_plan(scrubbed.text, reference, language)
            warnings.append("Réponse du modèle non exploitable, repli sur les règles déterministes.")
            log_event(logger, "assistant.llm_refusal_rejected")
        elif not _plan_is_usable(plan):
            # Prefer repairing forgotten task entries over throwing away a good answer.
            fallback = _rule_plan(scrubbed.text, reference, language)
            repaired = None if _is_refusal(plan.message) else _repair_task_references(plan, fallback)
            if repaired is not None:
                plan = repaired
                warnings.append("Références de tâches complétées à partir du plan déterministe.")
                log_event(logger, "assistant.llm_plan_repaired")
            else:
                plan = fallback
                warnings.append("Réponse du modèle non exploitable, repli sur les règles déterministes.")
                log_event(logger, "assistant.llm_plan_rejected")

        plan, calendar_inferred = _ensure_calendar(plan, reference)
        if calendar_inferred:
            warnings.append("Créneau agenda déduit de l’échéance explicite.")

        safe_plan, output_masked = self._scrub_plan(plan)
        if output_masked:
            warnings.append(f"{output_masked} donnée(s) masquée(s) dans la réponse du modèle.")
        return PlanResult(
            plan=safe_plan,
            mode="ollama" if plan is not None and not warnings_are_rules(warnings) else "rules",
            warnings=warnings,
            pii_masked=len(scrubbed.detections) + output_masked,
        )


_REFUSAL_MARKERS = (
    "désolé",
    "desole",
    "je ne peux pas",
    "ne peux pas",
    "assistant virtuel",
    "interagir avec des applications",
    "i'm sorry",
    "im sorry",
    "i cannot",
    "can't",
    "as an ai",
)


def _is_refusal(message: str) -> bool:
    low = message.lower()
    return any(marker in low for marker in _REFUSAL_MARKERS)


def _plan_is_usable(plan: AssistantPlan) -> bool:
    """A create plan needs tasks or tables; a clear plan is valid with empty collections."""

    if plan.action == "clear":
        return True

    tables_valid = all(
        table.columns
        and all(len(row) == len(table.columns) for row in table.rows)
        for table in plan.tables
    )
    if plan.tables and tables_valid and not plan.tasks:
        # A table-only answer is complete: it has no agenda/reminder references to anchor.
        return not plan.calendar and not plan.reminders
    if not plan.tasks:
        return False

    valid = set(range(len(plan.tasks)))
    return all(entry.task_index in valid for entry in plan.calendar) and all(
        reminder.task_index in valid for reminder in plan.reminders
    )


def _repair_task_references(plan: AssistantPlan, fallback: AssistantPlan) -> AssistantPlan | None:
    """Anchor usable model slots/reminders to deterministic tasks.

    Small models often emit a valid agenda slot and reminder but forget to repeat the
    task in `tasks`. Dropping the whole plan would hide the model's answer; filling only
    the missing task entries keeps the answer, the duration and the reminder intact.
    """

    if not fallback.tasks:
        return None
    referenced = [entry.task_index for entry in plan.calendar]
    referenced += [reminder.task_index for reminder in plan.reminders]
    if not referenced or max(referenced) >= len(fallback.tasks):
        return None

    tasks = list(plan.tasks)
    for index in range(max(referenced) + 1):
        if index < len(tasks):
            continue
        template = fallback.tasks[index]
        slot = next((entry for entry in plan.calendar if entry.task_index == index), None)
        tasks.append(
            template.model_copy(
                update={
                    "duration_minutes": (
                        slot.duration_minutes if slot and slot.duration_minutes else template.duration_minutes
                    ),
                    "due_text": (slot.start_text if slot and slot.start_text else template.due_text),
                }
            )
        )
    return plan.model_copy(update={"tasks": tasks})


def warnings_are_rules(warnings: list[str]) -> bool:
    """True when the deterministic planner produced the retained plan."""
    return any(
        word in warning
        for warning in warnings
        for word in ("repli sur les règles", "Mode règles", "LLM indisponible")
    )
