"""Validate persisted primary/support boundary runtime artifacts."""

import json
from pathlib import Path

import pytest

from modules.l4_taxonomy.contracts.primary_support_boundary_detection import (
    PrimarySupportBoundaryResult,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
ARTIFACT_ROOT = REPO_ROOT / "artifacts" / "primary_support_boundary_detection"

EXPECTED_ARTIFACTS = [
    ARTIFACT_ROOT / "single_l4" / "cfin_zfin60_job_aid.boundaries.json",
    ARTIFACT_ROOT / "multi_l4" / "clearing_job_aids.boundaries.json",
    ARTIFACT_ROOT / "training_reference" / "a100_slide_deck.boundaries.json",
    ARTIFACT_ROOT / "workshop_weak_source" / "bsr_control_2_crp_process.boundaries.json",
]


@pytest.mark.parametrize("artifact_path", EXPECTED_ARTIFACTS, ids=lambda path: path.name)
def test_persisted_boundary_artifact_validates(artifact_path: Path) -> None:
    result = PrimarySupportBoundaryResult.model_validate_json(artifact_path.read_text())

    assert result.schema_version == "primary_support_boundary_detection.v1"
    assert result.metadata.page_count == len(result.page_assignments)
    assert result.upstream_artifacts.candidate_schema_version == "l4_candidate_detection.v1"


@pytest.mark.parametrize("artifact_path", EXPECTED_ARTIFACTS, ids=lambda path: path.name)
def test_persisted_diagnostics_sidecar_exists(artifact_path: Path) -> None:
    diagnostics_path = artifact_path.with_name(
        artifact_path.name.replace(".boundaries.json", ".diagnostics.json")
    )
    diagnostics = json.loads(diagnostics_path.read_text())

    assert diagnostics["module_version"] == "primary_support_boundary_detection.v1"
    assert diagnostics["result_artifact_path"].endswith(artifact_path.name)
    assert diagnostics["diagnostics"]["page_assignment_count"] > 0
