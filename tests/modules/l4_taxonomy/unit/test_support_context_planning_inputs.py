"""Input and public API tests for support-context and L4 planning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modules.l4_taxonomy.support_context_and_l4_generation_plan.exceptions import (
    SupportContextPlanningInputError,
)
from modules.l4_taxonomy.support_context_and_l4_generation_plan.main import (
    build_support_context_and_l4_plans,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
INPUT_DIR = (
    REPO_ROOT
    / "input_examples"
    / "l4_candidate_detection"
    / "single_l4"
    / "CFIN ZFIN60 job Aid"
)
BOUNDARY_PATH = (
    REPO_ROOT
    / "artifacts"
    / "primary_support_boundary_detection"
    / "single_l4"
    / "cfin_zfin60_job_aid.boundaries.json"
)
DIAGNOSTICS_PATH = (
    REPO_ROOT
    / "artifacts"
    / "primary_support_boundary_detection"
    / "single_l4"
    / "cfin_zfin60_job_aid.diagnostics.json"
)


def test_public_api_returns_json_compatible_dict() -> None:
    text, payload, boundary, diagnostics = _inputs()

    result = build_support_context_and_l4_plans(
        boundary_artifact=boundary,
        boundary_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
    )

    assert isinstance(result, dict)
    assert result["schema_version"] == "support_context_and_l4_generation_plan.v1"
    assert result["document_id"] == "CFIN ZFIN60 job Aid"
    assert result["generation_plans"][0]["plan_status"] == "ready_for_generation"
    json.dumps(result)


def test_missing_boundary_diagnostics_fails_fast() -> None:
    text, payload, boundary, _diagnostics = _inputs()

    with pytest.raises(SupportContextPlanningInputError, match="boundary_diagnostics_artifact"):
        build_support_context_and_l4_plans(
            boundary_artifact=boundary,
            boundary_diagnostics_artifact={},
            document_text=text,
            payload=payload,
        )


def test_payload_document_mismatch_fails_fast() -> None:
    text, payload, boundary, diagnostics = _inputs()
    payload["document_id"] = "wrong-document"

    with pytest.raises(SupportContextPlanningInputError, match="payload document_id"):
        build_support_context_and_l4_plans(
            boundary_artifact=boundary,
            boundary_diagnostics_artifact=diagnostics,
            document_text=text,
            payload=payload,
        )


def _inputs() -> tuple[str, dict, dict, dict]:
    return (
        (INPUT_DIR / "text.txt").read_text(errors="replace"),
        json.loads((INPUT_DIR / "payload.json").read_text()),
        json.loads(BOUNDARY_PATH.read_text()),
        json.loads(DIAGNOSTICS_PATH.read_text()),
    )
