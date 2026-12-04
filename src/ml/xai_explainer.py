"""Human-readable, factor-attributed explanations for every recommendation."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.domain import LoadAssessment, ScoredFactor, StrictModel

_TEMPLATES: dict[str, dict[str, str]] = {
    "meeting_hours": {
        "en": "Scheduled meetings total {value:.1f}h, above the {baseline:.1f}h healthy ceiling.",
        "fr": "Les réunions planifiées totalisent {value:.1f} h, au-delà du plafond sain de {baseline:.1f} h.",
    },
    "consecutive_meeting_hours": {
        "en": "{value:.1f}h of back-to-back meetings were detected (recommended: {baseline:.1f}h).",
        "fr": "{value:.1f} h de réunions consécutives ont été détectées (recommandé : {baseline:.1f} h).",
    },
    "focus_hours": {
        "en": "Only {value:.1f}h of deep work remains versus a {baseline:.1f}h target.",
        "fr": "Seulement {value:.1f} h de concentration profonde subsiste contre {baseline:.1f} h recommandées.",
    },
    "context_switches": {
        "en": "{value:.0f} task-context switches fragment attention (baseline: {baseline:.0f}).",
        "fr": "{value:.0f} changements de contexte fragmentent l'attention (référence : {baseline:.0f}).",
    },
    "short_gaps": {
        "en": "{value:.0f} transitions are shorter than 15 minutes.",
        "fr": "{value:.0f} transitions durent moins de 15 minutes.",
    },
    "after_hours_minutes": {
        "en": "{value:.0f} minutes fall outside the agreed working window.",
        "fr": "{value:.0f} minutes se situent hors de la plage de travail convenue.",
    },
    "fragmentation_index": {
        "en": "Schedule fragmentation index is {value:.2f} (healthy: {baseline:.2f}).",
        "fr": "L'indice de fragmentation du calendrier est de {value:.2f} (sain : {baseline:.2f}).",
    },
    "sleep_hours": {
        "en": "Last recorded sleep was {value:.1f}h versus a {baseline:.1f}h target.",
        "fr": "Le dernier sommeil enregistré était de {value:.1f} h contre {baseline:.1f} h recommandées.",
    },
    "interruptions": {
        "en": "{value:.0f} interruptions were recorded (tolerated: {baseline:.0f}).",
        "fr": "{value:.0f} interruptions ont été enregistrées (toléré : {baseline:.0f}).",
    },
    "mood_proxy": {
        "en": "Self-reported mood is {value:.1f}/5 against a personal baseline of {baseline:.1f}/5.",
        "fr": "L'humeur déclarée est de {value:.1f}/5 contre une référence personnelle de {baseline:.1f}/5.",
    },
    "hrv_ms": {
        "en": "HRV is {value:.0f}ms versus {baseline:.0f}ms personal baseline.",
        "fr": "La VFC est de {value:.0f} ms contre {baseline:.0f} ms en référence personnelle.",
    },
    "recovery_minutes": {
        "en": "{value:.0f} minutes of genuine recovery were present (target: {baseline:.0f}).",
        "fr": "{value:.0f} minutes de récupération réelle étaient présentes (objectif : {baseline:.0f}).",
    },
}

_FALLBACK = {
    "en": "{label}: observed {value:.2f}, baseline {baseline:.2f}.",
    "fr": "{label} : observé {value:.2f}, référence {baseline:.2f}.",
}


class ExplainabilityReport(StrictModel):
    summary: str
    bullet_points: list[str]
    top_increasing: list[ScoredFactor]
    top_decreasing: list[ScoredFactor]
    counterfactual: str
    method: str
    limitations: list[str] = Field(default_factory=list)


class XAIExplainer:
    """Translates additive factor contributions into auditable natural language."""

    def explain(
        self,
        assessment: LoadAssessment,
        language: Literal["en", "fr"] = "en",
        max_bullets: int = 5,
    ) -> ExplainabilityReport:
        positive = sorted(
            (factor for factor in assessment.factors if factor.contribution > 0),
            key=lambda f: f.contribution,
            reverse=True,
        )
        negative = sorted(
            (factor for factor in assessment.factors if factor.contribution < 0),
            key=lambda f: f.contribution,
        )
        bullets = [
            self._sentence(factor, language)
            for factor in (positive + negative)[:max_bullets]
        ]
        if language == "fr":
            summary = (
                f"Charge cognitive estimée à {assessment.load_score:.0f}/100 "
                f"(niveau : {assessment.severity}). Les principaux facteurs sont : "
                + ", ".join(f.label.lower() for f in positive[:3])
                + "."
            )
            counterfactual = self._counterfactual(positive, language)
        else:
            summary = (
                f"Estimated cognitive load: {assessment.load_score:.0f}/100 "
                f"({assessment.severity}). Main drivers: "
                + ", ".join(f.label.lower() for f in positive[:3])
                + "."
            )
            counterfactual = self._counterfactual(positive, language)
        return ExplainabilityReport(
            summary=summary,
            bullet_points=bullets,
            top_increasing=positive[:3],
            top_decreasing=negative[:3],
            counterfactual=counterfactual,
            method=assessment.baseline_model_version + " + additive attribution",
            limitations=[
                "Attribution is associational, not causal.",
                "Behavioral signals may be missing; healthy defaults are used in that case.",
            ],
        )

    @staticmethod
    def _sentence(factor: ScoredFactor, language: Literal["en", "fr"]) -> str:
        template = _TEMPLATES.get(factor.name, _FALLBACK).get(language, _TEMPLATES.get(factor.name, _FALLBACK)["en"])
        sentence = template.format(
            value=factor.observed, baseline=factor.baseline, label=factor.label
        )
        sign = "+" if factor.contribution > 0 else ""
        return f"{sentence} Impact: {sign}{factor.contribution:.1f} points."

    @staticmethod
    def _counterfactual(positive: list[ScoredFactor], language: Literal["en", "fr"]) -> str:
        if not positive:
            return (
                "Aucun facteur aggravant détecté ; maintenir le rythme actuel."
                if language == "fr"
                else "No aggravating factor detected; maintain the current rhythm."
            )
        factor = positive[0]
        if language == "fr":
            return (
                f"Réduire « {factor.label.lower()} » de {factor.observed - factor.baseline:.1f} "
                f"unités ramènerait la charge d'environ {factor.contribution:.1f} points."
            )
        return (
            f"Reducing {factor.label.lower()} by {factor.observed - factor.baseline:.1f} units "
            f"would lower the score by about {factor.contribution:.1f} points."
        )
