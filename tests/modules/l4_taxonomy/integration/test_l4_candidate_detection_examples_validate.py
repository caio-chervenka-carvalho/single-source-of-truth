"""Validate contract example outputs for L4 candidate detection."""

import json
from pathlib import Path

import pytest

from modules.l4_taxonomy.contracts.l4_candidate_detection import (
    CandidateType,
    L4CandidateDetectionResult,
    OutputStatus,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
EXAMPLE_DIR = REPO_ROOT / "examples" / "l4_candidate_detection"
EXAMPLE_FILES = sorted(EXAMPLE_DIR.glob("*.example.json"))


def all_candidates(result: L4CandidateDetectionResult):
    return [
        *result.detected_candidates,
        *result.rejected_candidates,
        *result.non_l4_mentions,
    ]


@pytest.mark.parametrize("example_path", EXAMPLE_FILES, ids=lambda path: path.name)
def test_example_output_validates_against_pydantic_model(example_path: Path) -> None:
    data = json.loads(example_path.read_text())
    result = L4CandidateDetectionResult.model_validate(data)

    assert result.status == OutputStatus.CONTRACT_EXAMPLE
    assert result.schema_version == "l4_candidate_detection.v1"


@pytest.mark.parametrize("example_path", EXAMPLE_FILES, ids=lambda path: path.name)
def test_example_candidate_ids_are_unique(example_path: Path) -> None:
    result = L4CandidateDetectionResult.model_validate_json(example_path.read_text())
    candidate_ids = [candidate.candidate_id for candidate in all_candidates(result)]

    assert len(candidate_ids) == len(set(candidate_ids))


@pytest.mark.parametrize("example_path", EXAMPLE_FILES, ids=lambda path: path.name)
def test_example_generation_and_rejection_invariants(example_path: Path) -> None:
    result = L4CandidateDetectionResult.model_validate_json(example_path.read_text())

    for candidate in all_candidates(result):
        if candidate.should_generate_l4:
            assert candidate.evidence_spans
            assert candidate.candidate_type == CandidateType.PRIMARY_L4_CANDIDATE
        if candidate.candidate_type in {
            CandidateType.REJECTED_CANDIDATE,
            CandidateType.NON_L4_MENTION,
        }:
            assert candidate.rejection_reason is not None


def test_expected_contract_examples_exist() -> None:
    assert {path.name for path in EXAMPLE_FILES} == {
        "a100_slide_deck.example.json",
        "bsr_control_2_crp_process.example.json",
        "cfin_zfin60_job_aid.example.json",
        "clearing_job_aids.example.json",
    }


def test_clearing_example_contains_charge_off_write_off_l4() -> None:
    result = L4CandidateDetectionResult.model_validate_json(
        (EXAMPLE_DIR / "clearing_job_aids.example.json").read_text()
    )

    assert any(
        candidate.candidate_id == "clearing-charge-off-write-off-difference"
        and candidate.should_generate_l4
        for candidate in result.detected_candidates
    )
