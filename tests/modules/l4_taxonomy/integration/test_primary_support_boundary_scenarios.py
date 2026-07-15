"""Gold-scenario tests for primary/support boundary detection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modules.l4_taxonomy.contracts.primary_support_boundary_detection import (
    CandidateResolutionStatus,
    PageOwnershipType,
    PrimarySupportBoundaryResult,
    ProcessRelationshipRole,
    ResultResolutionStatus,
)
from modules.l4_taxonomy.primary_support_boundary_detection.main import (
    resolve_primary_support_and_boundaries,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
INPUT_ROOT = REPO_ROOT / "input_examples" / "l4_candidate_detection"
ROLE_ROOT = REPO_ROOT / "artifacts" / "source_document_role_classification"
CANDIDATE_ROOT = REPO_ROOT / "artifacts" / "l4_candidate_detection"

SCENARIOS = [
    pytest.param(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
        id="single_l4_zfin60",
    ),
    pytest.param(
        "multi_l4",
        "clearing_job_aids",
        INPUT_ROOT / "multi_l4" / "Clearing job aids",
        id="multi_l4_clearing",
    ),
    pytest.param(
        "training_reference",
        "a100_slide_deck",
        INPUT_ROOT / "training_reference" / "A100 slide deck",
        id="training_reference_a100",
    ),
    pytest.param(
        "workshop_weak_source",
        "bsr_control_2_crp_process",
        INPUT_ROOT / "workshop_weak_source" / "BSR – Control 2 & CRP Process",
        id="workshop_weak_source_bsr_crp",
    ),
]


@pytest.mark.parametrize(("scenario", "slug", "input_dir"), SCENARIOS)
def test_primary_support_boundary_scenarios_validate(
    scenario: str,
    slug: str,
    input_dir: Path,
) -> None:
    result = _resolve(scenario, slug, input_dir)

    assert result.schema_version == "primary_support_boundary_detection.v1"
    assert result.metadata.page_count == len(result.page_assignments)
    assert result.unassigned_pages == []
    assert {
        assignment.page_number for assignment in result.page_assignments
    } == set(range(1, result.metadata.page_count + 1))


def test_single_l4_confirms_zfin60_boundary() -> None:
    result = _resolve(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )

    assert result.resolution_status == ResultResolutionStatus.COMPLETED
    assert len(result.candidate_resolutions) == 1
    candidate = result.candidate_resolutions[0]
    assert candidate.candidate_status == CandidateResolutionStatus.CONFIRMED
    assert candidate.primary_t_code_or_app is not None
    assert candidate.primary_t_code_or_app.name == "ZFIN60"
    assert candidate.core_pages == [2, 3, 4, 5, 6]
    assert _assignment(result, 1).ownership_type == PageOwnershipType.NOISE
    assert all(_assignment(result, page).image_ids for page in [2, 3, 4, 5, 6])


def test_multi_l4_resolves_supporting_refs_and_overlap_pages() -> None:
    result = _resolve(
        "multi_l4",
        "clearing_job_aids",
        INPUT_ROOT / "multi_l4" / "Clearing job aids",
    )

    confirmed = [
        candidate
        for candidate in result.candidate_resolutions
        if candidate.candidate_status == CandidateResolutionStatus.CONFIRMED
    ]
    assert len(confirmed) == 4
    primary_by_id = {
        candidate.candidate_id: candidate.primary_t_code_or_app.name
        for candidate in confirmed
        if candidate.primary_t_code_or_app is not None
    }
    assert primary_by_id["clearing-automatic-f13"] == "F.13"
    assert primary_by_id["clearing-assignment-correction-fb02"] == "FB02"
    assert primary_by_id["clearing-manual-gl-f03"] == "F-03"
    assert primary_by_id["clearing-charge-off-write-off-difference"] == "F-03"

    relationship_roles = {
        relationship.reference_name: relationship.role
        for relationship in result.process_relationships
    }
    assert relationship_roles["FAGLL03"] == ProcessRelationshipRole.INVESTIGATION_PROCESS
    assert relationship_roles["FBB1"] == ProcessRelationshipRole.SUPPORTING_PROCESS

    assert _assignment(result, 7).ownership_type == PageOwnershipType.TRANSITION
    assert _assignment(result, 13).ownership_type == PageOwnershipType.TRANSITION
    assert _assignment(result, 22).ownership_type == PageOwnershipType.SHARED_SUPPORT
    assert result.traceability_summary.overlap_page_count == 3
    assert len(result.page_assignments) == 25

    manual = _candidate(result, "clearing-manual-gl-f03")
    chargeoff = _candidate(result, "clearing-charge-off-write-off-difference")
    assert manual.core_pages == [14, 15, 16, 17, 23, 24, 25]
    assert manual.transition_pages == [13]
    assert manual.shared_pages == [22]
    assert chargeoff.core_pages == [18, 19, 20, 21]
    assert chargeoff.shared_pages == [22]


def test_training_reference_remains_review_required_without_finalized_l4() -> None:
    result = _resolve(
        "training_reference",
        "a100_slide_deck",
        INPUT_ROOT / "training_reference" / "A100 slide deck",
    )

    assert result.resolution_status == ResultResolutionStatus.REQUIRES_REVIEW
    assert result.traceability_summary.confirmed_candidate_count == 0
    assert all(
        candidate.candidate_status == CandidateResolutionStatus.REQUIRES_REVIEW
        for candidate in result.candidate_resolutions
    )
    assert all(not candidate.should_generate_l4 for candidate in result.candidate_resolutions)


def test_workshop_weak_source_has_no_unsupported_confirmed_boundary() -> None:
    result = _resolve(
        "workshop_weak_source",
        "bsr_control_2_crp_process",
        INPUT_ROOT / "workshop_weak_source" / "BSR – Control 2 & CRP Process",
    )

    assert result.resolution_status == ResultResolutionStatus.REQUIRES_REVIEW
    assert result.traceability_summary.confirmed_candidate_count == 0
    assert result.candidate_resolutions[0].candidate_status == CandidateResolutionStatus.REJECTED
    assert {1, 5, 6, 9}.issubset(
        {
            assignment.page_number
            for assignment in result.page_assignments
            if assignment.ownership_type == PageOwnershipType.UNRESOLVED
        }
    )


def _resolve(scenario: str, slug: str, input_dir: Path) -> PrimarySupportBoundaryResult:
    role = json.loads((ROLE_ROOT / scenario / f"{slug}.classification.json").read_text())
    candidate = json.loads((CANDIDATE_ROOT / scenario / f"{slug}.candidates.json").read_text())
    diagnostics = json.loads((CANDIDATE_ROOT / scenario / f"{slug}.diagnostics.json").read_text())
    text = (input_dir / "text.txt").read_text(errors="replace")
    payload = json.loads((input_dir / "payload.json").read_text())

    result = resolve_primary_support_and_boundaries(
        role,
        candidate,
        diagnostics,
        text,
        payload,
    )
    return PrimarySupportBoundaryResult.model_validate(result)


def _assignment(result: PrimarySupportBoundaryResult, page_number: int):
    for assignment in result.page_assignments:
        if assignment.page_number == page_number:
            return assignment
    raise AssertionError(f"Missing page assignment for page {page_number}.")


def _candidate(result: PrimarySupportBoundaryResult, candidate_id: str):
    for candidate in result.candidate_resolutions:
        if candidate.candidate_id == candidate_id:
            return candidate
    raise AssertionError(f"Missing candidate {candidate_id}.")
