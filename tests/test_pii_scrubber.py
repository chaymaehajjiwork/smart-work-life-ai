"""Privacy regression tests for pre-LLM PII masking (RGPD / Law 09-08)."""

from __future__ import annotations

import pytest

from src.config import Settings
from src.governance.pii_scrubber import PIIGate, PIILeakError, PIIScrubber, assert_no_pii


def test_scrubber_masks_email_name_project_code_and_confidential_marker(settings: Settings) -> None:
    scrubber = PIIScrubber(settings)
    raw = (
        "Jean Dupont (jean.dupont@example.com) prépare PROJ-ALPHA-42 "
        "avec un document CONFIDENTIEL pour le board."
    )
    result = scrubber.scrub_text(raw)

    assert result.safe is True
    assert len(result.detections) >= 4
    for secret in ("Jean Dupont", "jean.dupont@example.com", "PROJ-ALPHA-42", "CONFIDENTIEL"):
        assert secret not in result.text
    kinds = {detection.kind for detection in result.detections}
    assert {"EMAIL", "PERSON", "PROJECT_CODE", "CONFIDENTIAL_MARKER"}.issubset(kinds)
    assert all(token.startswith("[PII_") for token in result.text.split() if token.startswith("[PII_"))


def test_scrub_result_is_one_way_and_gate_fails_closed(settings: Settings) -> None:
    scrubber = PIIScrubber(settings)
    gate = PIIGate(scrubber)
    clean = scrubber.scrub_text("Contact jean.dupont@example.com au sujet de PRJ-SECRET-7")

    gate.assert_clean(clean)
    assert "jean.dupont" not in clean.text
    assert "PRJ-SECRET-7" not in clean.text
    assert clean.original_sha256 != clean.text

    for value in ("raw@example.com", "PROJ-TOPSECRET", "CONFIDENTIEL"):
        with pytest.raises(PIILeakError):
            assert_no_pii(value)


def test_event_scrubbing_produces_typed_proof(settings: Settings) -> None:
    from datetime import timedelta

    from tests.conftest import REFERENCE, make_event

    scrubber = PIIScrubber(settings)
    event = make_event(
        "evt-1",
        "Sync with Jean Dupont",
        REFERENCE + timedelta(hours=1),
        attendees=["marie.curie@institut.fr"],
    )
    wrapped = scrubber.scrub_event(event)

    assert wrapped.safe is True
    assert "Jean Dupont" not in wrapped.event.title
    assert "marie.curie@institut.fr" not in " ".join(wrapped.event.attendees)
    PIIGate(scrubber).assert_clean(wrapped)
