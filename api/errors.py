"""Typed application errors translated by the FastAPI exception handlers."""

from __future__ import annotations


class PipelineValidationError(ValueError):
    """Data failed a governance gate (quality, privacy or policy)."""


class OptimizationError(RuntimeError):
    """The agent could not produce a feasible, guardrail-compliant plan."""
