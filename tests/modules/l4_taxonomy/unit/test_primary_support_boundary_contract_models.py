"""Model invariant tests for primary/support boundary contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from modules.l4_taxonomy.contracts.primary_support_boundary_detection import (
    PrimarySupportBoundaryResult,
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
DIAGNOSTICS_PATH = (
    REPO_ROOT
    / "artifacts"
    / "l4_candidate_detection"
    / "single_l4"
    / "cfin_zfin60_job_aid.diagnostics.json"
)


def test_result_rejects_duplicate_candidate_ids() -> None:
    data = _valid_result_data()
    data["candidate_resolutions"].append(dict(data["candidate_resolutions"][0]))

    with pytest.raises(ValidationError, match="candidate_id values must be unique"):
        PrimarySupportBoundaryResult.model_validate(data)


def test_result_rejects_invalid_page_number() -> None:
    data = _valid_result_data()
    data["page_assignments"][0]["page_number"] = 999

    with pytest.raises(ValidationError, match="page references"):
        PrimarySupportBoundaryResult.model_validate(data)


def test_result_rejects_unaccounted_page() -> None:
    data = _valid_result_data()
    data["page_assignments"] = data["page_assignments"][1:]

    with pytest.raises(ValidationError, match="Every page"):
        PrimarySupportBoundaryResult.model_validate(data)


def test_result_rejects_multi_candidate_page_without_shared_type() -> None:
    data = _valid_result_data()
    first = data["page_assignments"][0]
    first["candidate_ids"] = [data["candidate_resolutions"][0]["candidate_id"], "unknown"]

    with pytest.raises(ValidationError, match="candidate_ids must exist"):
        PrimarySupportBoundaryResult.model_validate(data)


def _valid_result_data() -> dict:
    text = (INPUT_DIR / "text.txt").read_text(errors="replace")
    payload = json.loads((INPUT_DIR / "payload.json").read_text())
    role = json.loads(ROLE_PATH.read_text())
    candidate = json.loads(CANDIDATE_PATH.read_text())
    diagnostics = json.loads(DIAGNOSTICS_PATH.read_text())
    return resolve_primary_support_and_boundaries(
        role,
        candidate,
        diagnostics,
        text,
        payload,
    )
