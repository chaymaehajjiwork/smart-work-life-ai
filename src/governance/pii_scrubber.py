"""Privacy-by-design PII detection and irreversible tokenisation engine.

Design contract
---------------
* Scrubbing happens BEFORE vector indexing, LLM prompting, feature persistence or logs.
* Detected values are replaced by HMAC-SHA256 tokens. The raw value is never stored and
  cannot be recovered from the token without the deployment secret (and even then we do
  not implement a reverse map -- tokens are one-way pseudonyms).
* ``PIIGate.assert_clean`` fails closed: any unscrubbed payload raises ``PIILeakError``.
* Regex detectors cover structured identifiers; a heuristic NER covers personal and
  organisational names. If ``spaCy`` is installed with a configured model it is used as
  an additional detector; results from all detectors are unioned (defence in depth).
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import threading
from functools import lru_cache
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Iterable, Sequence

from pydantic import ConfigDict, Field

from src.config import Settings, get_settings
from src.domain import ScheduleEvent, StrictModel
from src.observability import get_logger, log_event

logger = get_logger(__name__)


class PIILeakError(ValueError):
    """Raised when unscrubbed or residual PII is about to cross a trust boundary."""


@dataclass(frozen=True)
class PIIDetection:
    kind: str
    start: int
    end: int
    value: str
    confidence: float
    detector: str
    token: str = ""

    @property
    def span(self) -> tuple[int, int]:
        return self.start, self.end


class ScrubResult(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    original_sha256: str
    detections: list[PIIDetection] = Field(default_factory=list)
    safe: bool
    scrubbed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    scrubber_version: str = "pii-engine-2.0.0"

    @property
    def changed(self) -> bool:
        return bool(self.detections)


class FieldScrubReport(StrictModel):
    results: dict[str, ScrubResult]


class ScrubbedEvent(StrictModel):
    """Type-level proof that an event passed through the scrubber."""

    event: ScheduleEvent
    report: FieldScrubReport
    safe: bool

    @classmethod
    def from_event(cls, event: ScheduleEvent, scrubber: PIIScrubber) -> ScrubbedEvent:
        return scrubber.scrub_event(event)

    def all_text(self) -> str:
        return " ".join(
            [
                self.event.title,
                self.event.location or "",
                self.event.description or "",
                " ".join(self.event.attendees),
            ]
        )


@dataclass(frozen=True)
class _PatternDetector:
    kind: str
    pattern: re.Pattern[str]
    priority: int
    confidence: float
    validator: Callable[[str], bool] | None = None

    @property
    def detector(self) -> str:
        return f"regex:{self.kind.lower()}"


def _luhn_valid(value: str) -> bool:
    digits = [int(ch) for ch in value if ch.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _iban_valid(value: str) -> bool:
    compact = re.sub(r"\s+", "", value).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", compact):
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    return int(numeric) % 97 == 1


_NAME_STOPWORDS = frozenset(
    """
    monday tuesday wednesday thursday friday saturday sunday today tomorrow weekly daily monthly
    meeting sync standup review planning focus deep work lunch coffee break team project sprint
    design product legal finance marketing board all hands one oneonone kpi okr q1 q2 q3 q4
    stand up check in retro demo interview workshop conference training offsite personal travel
    urgent important task report update discussion session block time agile scrum hr it r d
    google sheets sheet calendar agenda drive docs gmail microsoft excel outlook teams slack
    notion trello asana zoom windows mac iphone android
    """.split()
)

_ORG_SUFFIXES = (
    r"SARL|SASU|SAS|SA|GmbH|Inc\.?|LLC|Ltd\.?|Corp\.?|Corporation|Group|Holdings|"
    r"Technologies|Solutions|Systems|Labs|Capital|Partners|Consulting"
)


def _build_patterns() -> list[_PatternDetector]:
    return [
        _PatternDetector(
            "EMAIL",
            re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
            100,
            0.99,
        ),
        _PatternDetector(
            "CREDIT_CARD",
            re.compile(r"\b(?:\d[ \-]?){13,19}\b"),
            95,
            0.97,
            _luhn_valid,
        ),
        _PatternDetector(
            "IBAN",
            re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}\b"),
            94,
            0.99,
            _iban_valid,
        ),
        _PatternDetector(
            "NATIONAL_ID",
            re.compile(r"\b[12]\d{2}(?:0[1-9]|1[0-2])(?:2[AB]|\d{2})\d{5}\d{2}\b"),
            93,
            0.95,
        ),
        _PatternDetector(
            "API_KEY",
            re.compile(r"\b(?:sk|pk|api|token|bearer)[_\-][A-Za-z0-9_\-]{16,}\b", re.I),
            92,
            0.96,
        ),
        _PatternDetector(
            "PHONE",
            re.compile(
                r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{1,4}\)[\s.\-]?)?"
                r"\d{2,4}(?:[\s.\-]\d{2,4}){2,4}(?!\w)"
            ),
            80,
            0.80,
            lambda v: not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v),
        ),
        _PatternDetector(
            "IP_ADDRESS",
            re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
            85,
            0.93,
            lambda v: all(0 <= int(p) <= 255 for p in v.split(".")),
        ),
        _PatternDetector("URL", re.compile(r"\bhttps?://[^\s<>\"]+", re.I), 84, 0.92),
        _PatternDetector(
            "PROJECT_CODE",
            re.compile(r"\b(?:PROJ|PRJ|PROJET|PROJECT)[-_ ]?[A-Z0-9]{2,12}(?:[-_][A-Z0-9]{2,8}){0,2}\b"),
            91,
            0.93,
        ),
        _PatternDetector(
            "CONFIDENTIAL_MARKER",
            re.compile(
                r"\b(?:confidentiel(?:le)?|confidential|secret|top[ -]secret|internal use only|"
                r"need[ -]to[ -]know|classification\s*[:=]?\s*[A-Z0-9_-]{2,20})\b",
                re.I,
            ),
            90,
            0.95,
        ),
        _PatternDetector(
            "ORGANIZATION",
            re.compile(rf"\b(?:[A-Z][\w&'’\-]+(?:\s+[A-Z][\w&'’\-]+)*\s+)?(?:{_ORG_SUFFIXES})\b"),
            70,
            0.88,
        ),
    ]


class NEREngine:
    """Named entity recognition with deterministic fallback and optional spaCy boost."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._nlp: object | None = None
        self._lock = threading.Lock()
        self._backend = "heuristic"
        if self.settings.ner_backend != "heuristic":
            self._try_spacy()

    def _try_spacy(self) -> None:
        try:
            import spacy  # type: ignore[import-not-found]

            with self._lock:
                self._nlp = spacy.load(self.settings.ner_model)  # type: ignore[attr-defined]
                self._backend = "spacy"
        except Exception as exc:  # model not installed is the normal offline case
            if self.settings.ner_backend == "spacy":
                logger.warning("spaCy backend requested but unavailable: %s", exc)
            self._backend = "heuristic"

    @property
    def backend(self) -> str:
        return self._backend

    def detect(self, text: str, issue_token: Callable[[str, str, float, str], str]) -> list[PIIDetection]:
        found: list[PIIDetection] = []
        if self._nlp is not None:
            try:
                doc = self._nlp(text)  # type: ignore[operator]
                for ent in doc.ents:  # type: ignore[attr-defined]
                    if ent.label_ in {"PER", "PERSON", "ORG", "LOC", "GPE"}:
                        kind = "PERSON" if ent.label_ in {"PER", "PERSON"} else "ORGANIZATION"
                        found.append(
                            PIIDetection(
                                kind=kind,
                                start=ent.start_char,  # type: ignore[attr-defined]
                                end=ent.end_char,  # type: ignore[attr-defined]
                                value=ent.text,  # type: ignore[attr-defined]
                                confidence=0.94,
                                detector=f"spacy:{ent.label_}",  # type: ignore[attr-defined]
                                token=issue_token(ent.text, kind, 0.94, "spacy"),  # type: ignore[attr-defined]
                            )
                        )
            except Exception as exc:  # pragma: no cover - defensive third-party isolation
                log_event(logger, "ner.spacy_failure", level=logging.WARNING, error=str(exc))
        found.extend(self._heuristic_names(text, issue_token))
        return found

    @staticmethod
    def _heuristic_names(
        text: str, issue_token: Callable[[str, str, float, str], str]
    ) -> list[PIIDetection]:
        found: list[PIIDetection] = []
        for match in re.finditer(r"\b[A-Z][a-zÀ-ÿ'’\-]{1,}(?:\s+[A-Z][a-zÀ-ÿ'’\-]{1,}){0,2}\b", text):
            chunks = list(re.finditer(r"[^\s]+", match.group(0)))
            # Drop sentence-leading / trailing schedule jargon ("Sync Jean Dupont",
            # "Review Marie Curie Team") instead of discarding the whole match.
            while chunks and chunks[0].group(0).lower() in _NAME_STOPWORDS:
                chunks.pop(0)
            while chunks and chunks[-1].group(0).lower() in _NAME_STOPWORDS:
                chunks.pop()
            if not chunks:
                continue
            start = match.start() + chunks[0].start()
            end = match.start() + chunks[-1].end()
            value = text[start:end]
            words = [w.lower() for w in value.split()]
            if len(words) < 2 and not re.search(r"(?:attendee|organizer|owner|contact)\s*:\s*$", text[:start], re.I):
                continue
            # A single capitalized word before an org suffix is handled by the org detector.
            if re.match(rf"^{re.escape(value)}\s+(?:{_ORG_SUFFIXES})\b", text[end:]):
                continue
            confidence = 0.82 if len(words) >= 2 else 0.70
            found.append(
                PIIDetection(
                    kind="PERSON",
                    start=start,
                    end=end,
                    value=value,
                    confidence=confidence,
                    detector="heuristic-ner",
                    token=issue_token(value, "PERSON", confidence, "heuristic-ner"),
                )
            )
        return found


class PIIScrubber:
    """Detects, tokenises and verifies PII across text and schedule payloads."""

    VERSION = "pii-engine-2.0.0"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._key = self.settings.pii_key()
        self._patterns = _build_patterns()
        self._ner = NEREngine(self.settings)
        self._lock = threading.Lock()

    def _token(self, value: str, kind: str, confidence: float, detector: str) -> str:
        digest = hmac.new(self._key, f"{kind}:{value.strip().lower()}".encode("utf-8"), hashlib.sha256)
        return f"[PII_{kind}_{digest.hexdigest()[:10]}]"

    def _detect(self, text: str) -> list[PIIDetection]:
        def issue(raw: str, kind: str, conf: float, detector: str) -> str:
            return self._token(raw, kind, conf, detector)

        detections: list[PIIDetection] = []
        for spec in self._patterns:
            for match in spec.pattern.finditer(text):
                raw = match.group(0).strip()
                if spec.validator is not None and not spec.validator(raw):
                    continue
                detections.append(
                    PIIDetection(
                        kind=spec.kind,
                        start=match.start(),
                        end=match.end(),
                        value=raw,
                        confidence=spec.confidence,
                        detector=spec.detector,
                        token=issue(raw, spec.kind, spec.confidence, spec.detector),
                    )
                )
        detections.extend(self._ner.detect(text, issue))

        # Resolve overlaps by priority, then confidence, then earliest position.
        selected: list[PIIDetection] = []
        for candidate in sorted(
            detections,
            key=lambda d: (
                -next((s.priority for s in self._patterns if s.kind == d.kind), 60),
                -d.confidence,
                d.start,
            ),
        ):
            if any(candidate.start < d.end and d.start < candidate.end for d in selected):
                continue
            selected.append(candidate)
        return sorted(selected, key=lambda d: d.start)

    def detect(self, text: str) -> list[PIIDetection]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return self._detect(text)

    def scrub_text(self, text: str) -> ScrubResult:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        detections = self._detect(text)
        pieces: list[str] = []
        cursor = 0
        for detection in detections:
            pieces.append(text[cursor : detection.start])
            pieces.append(detection.token)
            cursor = detection.end
        pieces.append(text[cursor:])
        scrubbed = "".join(pieces)
        # Mask our own pseudonyms before verifying: token digests must not be
        # mistaken for identifiers (e.g. a 10-hex-digit national-ID-like span).
        masked = re.sub(r"\[PII_[A-Z_]+_[0-9a-f]{10}\]", lambda m: " " * len(m.group(0)), scrubbed)
        residual = [d for d in self._detect(masked) if d.kind not in {"PERSON", "ORGANIZATION"}]
        safe = not residual
        if not safe:
            log_event(
                logger,
                "pii.residual_detected",
                level=logging.ERROR,
                kinds=sorted({d.kind for d in residual}),
                original_sha256=digest,
            )
        return ScrubResult(
            text=scrubbed,
            original_sha256=digest,
            detections=detections,
            safe=safe,
            scrubber_version=self.VERSION,
        )

    def scrub_event(self, event: ScheduleEvent) -> ScrubbedEvent:
        fields = {
            "title": event.title,
            "description": event.description or "",
            "location": event.location or "",
            "attendees": " | ".join(event.attendees),
        }
        results: dict[str, ScrubResult] = {name: self.scrub_text(value) for name, value in fields.items()}
        attendees: list[str] = []
        if event.attendees:
            # Re-split the scrubbed attendee string so each pseudonym stays a separate entry.
            attendees = [p.strip() for p in results["attendees"].text.split("|") if p.strip()]
        scrubbed_event = ScheduleEvent(
            id=event.id,
            title=results["title"].text,
            start=event.start,
            end=event.end,
            attendees=attendees,
            location=results["location"].text or None,
            description=results["description"].text or None,
            category=event.category,
            priority=event.priority,
            source=event.source,
        )
        safe = all(result.safe for result in results.values())
        return ScrubbedEvent(event=scrubbed_event, report=FieldScrubReport(results=results), safe=safe)

    def scrub_events(self, events: Iterable[ScheduleEvent]) -> list[ScrubbedEvent]:
        return [self.scrub_event(event) for event in events]


class PIIGate:
    """Enforces that only scrubbed payloads reach retrieval, LLM or feature stores."""

    def __init__(self, scrubber: PIIScrubber | None = None) -> None:
        self.scrubber = scrubber or PIIScrubber()

    def assert_clean(self, *payloads: ScrubResult | ScrubbedEvent | Sequence[ScrubbedEvent]) -> None:
        for payload in payloads:
            if isinstance(payload, (str, bytes)):
                raise PIILeakError("raw text passed the PII gate without scrubbing")
            if isinstance(payload, ScrubResult):
                if not payload.safe:
                    raise PIILeakError("unscrubbed or residual PII detected in text payload")
            elif isinstance(payload, ScrubbedEvent):
                if not payload.safe:
                    raise PIILeakError(f"event {payload.event.id!r} failed PII verification")
            elif isinstance(payload, Sequence):
                for item in payload:
                    self.assert_clean(item)
            else:
                raise PIILeakError(f"unsupported payload type: {type(payload).__name__}")

    def scrubbing_required(self, callable_: Callable) -> Callable:
        """Decorator for functions whose text arguments must be pre-scrubbed."""

        def wrapper(*args: object, **kwargs: object) -> object:
            for value in list(args) + list(kwargs.values()):
                if isinstance(value, (ScrubResult, ScrubbedEvent)):
                    self.assert_clean(value)
            return callable_(*args, **kwargs)

        wrapper.__name__ = getattr(callable_, "__name__", "guarded")
        return wrapper


@lru_cache(maxsize=1)
def _default_scrubber() -> PIIScrubber:
    return PIIScrubber()


def assert_no_pii(text: str) -> None:
    """Fail-closed helper used by tool guardrails."""
    detections = _default_scrubber().detect(text)
    if detections:
        raise PIILeakError(f"PII detected: {sorted({d.kind for d in detections})}")
