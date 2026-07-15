"""Input validation tests for primary/support boundary detection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modules.l4_taxonomy.primary_support_boundary_detection.exceptions import (
    PrimarySupportBoundaryInputError,
)
from modules.l4_taxonomy.primary_support_boundary_detection.main import (
    resolve_primary_support_and_boundaries,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
INPUT_DIR = (
    REPO_ROOT
    / "input_examples"
    / "l4_candidate_detection"
    / "single_l4"
    / "CFIN ZFIN60 job Aid"
)
ROLE_PATH = (
    REPO_ROOT
    / "artifacts"
    / "source_document_role_classification"
    / "single_l4"
    / "cfin_zfin60_job_aid.classification.json"
)
CANDIDATE_PATH = (
    REPO_ROOT
    / "artifacts"
    / "l4_candidate_detection"
    / "single_l4"
    / "cfin_zfin60_job_aid.candidates.json"
)
MISNAMED_CLASSIFICATION_PATH = (
    REPO_ROOT
    / "artifacts"
    / "l4_candidate_detection"
    / "single_l4"
    / "cfin_zfin60_job_aid.classification.json"
)
DIAGNOSTICS_PATH = (
    REPO_ROOT
    / "artifacts"
    / "l4_candidate_detection"
    / "single_l4"
    / "cfin_zfin60_job_aid.diagnostics.json"
)


def test_rejects_misnamed_candidate_artifact_as_classification() -> None:
    text, payload, _role, candidate, diagnostics = _inputs()
    misnamed = json.loads(MISNAMED_CLASSIFICATION_PATH.read_text())

    with pytest.raises(PrimarySupportBoundaryInputError, match="source_document_role"):
        resolve_primary_support_and_boundaries(
            misnamed,
            candidate,
            diagnostics,
            text,
            payload,
        )


def test_missing_diagnostics_artifact_fails_fast() -> None:
    text, payload, role, candidate, _diagnostics = _inputs()

    with pytest.raises(PrimarySupportBoundaryInputError, match="diagnostics_artifact"):
        resolve_primary_support_and_boundaries(
            role,
            candidate,
            {},
            text,
            payload,
        )


def test_fingerprint_mismatch_fails_fast() -> None:
    text, payload, role, candidate, diagnostics = _inputs()
    diagnostics["input_fingerprint"] = "wrong"

    with pytest.raises(PrimarySupportBoundaryInputError, match="input_fingerprint"):
        resolve_primary_support_and_boundaries(
            role,
            candidate,
            diagnostics,
            text,
            payload,
        )


def test_public_api_returns_json_compatible_dict() -> None:
    text, payload, role, candidate, diagnostics = _inputs()

    result = resolve_primary_support_and_boundaries(
        role,
        candidate,
        diagnostics,
        text,
        payload,
    )

    assert isinstance(result, dict)
    assert result["schema_version"] == "primary_support_boundary_detection.v1"
    assert result["document_id"] == "CFIN ZFIN60 job Aid"
    assert result["candidate_resolutions"][0]["candidate_status"] == "confirmed"


def _inputs() -> tuple[str, dict, dict, dict, dict]:
    return (
        (INPUT_DIR / "text.txt").read_text(errors="replace"),
        json.loads((INPUT_DIR / "payload.json").read_text()),
        json.loads(ROLE_PATH.read_text()),
        json.loads(CANDIDATE_PATH.read_text()),
        json.loads(DIAGNOSTICS_PATH.read_text()),
    )
