"""Model invariant tests for support-context and L4 planning contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from modules.l4_taxonomy.contracts.support_context_and_l4_generation_plan import (
    SupportContextAndL4PlanResult,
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


def test_valid_result_model_validates() -> None:
    result = SupportContextAndL4PlanResult.model_validate(_valid_result_data())

    assert result.schema_version == "support_context_and_l4_generation_plan.v1"
    assert result.generation_plans[0].plan_status == "ready_for_generation"


def test_ready_plan_rejects_missing_procedure_outline() -> None:
    data = _valid_result_data()
    data["generation_plans"][0]["procedure_outline"] = []
    data["candidate_contexts"][0]["generation_plan"]["procedure_outline"] = []

    with pytest.raises(ValidationError, match="procedure_outline"):
        SupportContextAndL4PlanResult.model_validate(data)


def test_plan_rejects_duplicate_section_order() -> None:
    data = _valid_result_data()
    sections = data["generation_plans"][0]["section_sequence"]
    sections[1]["sequence"] = sections[0]["sequence"]
    nested_sections = data["candidate_contexts"][0]["generation_plan"]["section_sequence"]
    nested_sections[1]["sequence"] = nested_sections[0]["sequence"]

    with pytest.raises(ValidationError, match="section sequence"):
        SupportContextAndL4PlanResult.model_validate(data)


def test_included_image_requires_placement_target() -> None:
    data = _valid_result_data()
    image = data["generation_plans"][0]["images_to_include"][0]
    image["target_section_id"] = None
    image["target_step_group_id"] = None
    nested_image = data["candidate_contexts"][0]["generation_plan"]["images_to_include"][0]
    nested_image["target_section_id"] = None
    nested_image["target_step_group_id"] = None

    with pytest.raises(ValidationError, match="target section or step group"):
        SupportContextAndL4PlanResult.model_validate(data)


def _valid_result_data() -> dict:
    text = (INPUT_DIR / "text.txt").read_text(errors="replace")
    payload = json.loads((INPUT_DIR / "payload.json").read_text())
    boundary = json.loads(BOUNDARY_PATH.read_text())
    diagnostics = json.loads(DIAGNOSTICS_PATH.read_text())
    return build_support_context_and_l4_plans(
        boundary,
        diagnostics,
        text,
        payload,
    )
