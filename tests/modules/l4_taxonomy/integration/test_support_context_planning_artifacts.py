"""Validate persisted support-context and L4 planning runtime artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modules.l4_taxonomy.contracts.support_context_and_l4_generation_plan import (
    SupportContextAndL4PlanResult,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
ARTIFACT_ROOT = REPO_ROOT / "artifacts" / "support_context_and_l4_generation_plan"

EXPECTED_ARTIFACTS = [
    ARTIFACT_ROOT / "single_l4" / "cfin_zfin60_job_aid.plan.json",
    ARTIFACT_ROOT / "multi_l4" / "clearing_job_aids.plan.json",
    ARTIFACT_ROOT / "training_reference" / "a100_slide_deck.plan.json",
    ARTIFACT_ROOT / "workshop_weak_source" / "bsr_control_2_crp_process.plan.json",
]


@pytest.mark.parametrize("artifact_path", EXPECTED_ARTIFACTS, ids=lambda path: path.name)
def test_persisted_planning_artifact_validates(artifact_path: Path) -> None:
    result = SupportContextAndL4PlanResult.model_validate_json(artifact_path.read_text())

    assert result.schema_version == "support_context_and_l4_generation_plan.v1"
    assert result.metadata.page_count > 0
    assert result.upstream_artifacts.boundary_schema_version == (
        "primary_support_boundary_detection.v1"
    )


@pytest.mark.parametrize("artifact_path", EXPECTED_ARTIFACTS, ids=lambda path: path.name)
def test_persisted_planning_diagnostics_sidecar_exists(artifact_path: Path) -> None:
    diagnostics_path = artifact_path.with_name(
        artifact_path.name.replace(".plan.json", ".diagnostics.json")
    )
    diagnostics = json.loads(diagnostics_path.read_text())

    assert diagnostics["module_version"] == "support_context_and_l4_generation_plan.v1"
    assert diagnostics["result_artifact_path"].endswith(artifact_path.name)
    assert diagnostics["diagnostics"]["candidate_context_count"] >= 1
