"""Gold-scenario tests for L4 candidate detection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modules.l4_taxonomy.contracts.l4_candidate_detection import (
    L4CandidateDetectionResult,
)
from modules.l4_taxonomy.l4_candidate_detection.main import detect_l4_candidates

REPO_ROOT = Path(__file__).resolve().parents[4]
INPUT_ROOT = REPO_ROOT / "input_examples" / "l4_candidate_detection"
CLASSIFICATION_ROOT = REPO_ROOT / "artifacts" / "source_document_role_classification"
GOLD_ROOT = REPO_ROOT / "gold_outputs" / "l4_candidate_detection"

SCENARIOS = [
    pytest.param(
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
        CLASSIFICATION_ROOT / "single_l4" / "cfin_zfin60_job_aid.classification.json",
        GOLD_ROOT / "single_l4" / "cfin_zfin60_job_aid.expected.json",
        id="single_l4_zfin60",
    ),
    pytest.param(
        INPUT_ROOT / "multi_l4" / "Clearing job aids",
        CLASSIFICATION_ROOT / "multi_l4" / "clearing_job_aids.classification.json",
        GOLD_ROOT / "multi_l4" / "clearing_job_aids.expected.json",
        id="multi_l4_clearing",
    ),
    pytest.param(
        INPUT_ROOT / "training_reference" / "A100 slide deck",
        CLASSIFICATION_ROOT / "training_reference" / "a100_slide_deck.classification.json",
        GOLD_ROOT / "training_reference" / "a100_slide_deck.expected.json",
        id="training_reference_a100",
    ),
    pytest.param(
        INPUT_ROOT / "workshop_weak_source" / "BSR – Control 2 & CRP Process",
        CLASSIFICATION_ROOT
        / "workshop_weak_source"
        / "bsr_control_2_crp_process.classification.json",
        GOLD_ROOT / "workshop_weak_source" / "bsr_control_2_crp_process.expected.json",
        id="workshop_weak_source_bsr_crp",
    ),
]


@pytest.mark.parametrize(("input_dir", "classification_path", "gold_path"), SCENARIOS)
def test_candidate_detection_matches_gold_business_decisions(
    input_dir: Path,
    classification_path: Path,
    gold_path: Path,
) -> None:
    result = _detect(input_dir, classification_path)
    gold = L4CandidateDetectionResult.model_validate_json(gold_path.read_text())

    assert result.schema_version == "l4_candidate_detection.v1"
    assert result.document_id == gold.document_id
    assert result.source_file_name == gold.source_file_name
    assert result.document_role.primary_role == gold.document_role.primary_role
    assert result.metadata.page_count == gold.metadata.page_count

    assert _candidate_summary(result.detected_candidates) == _candidate_summary(
        gold.detected_candidates
    )
    assert _rejected_summary(result.rejected_candidates) == _rejected_summary(
        gold.rejected_candidates
    )
    assert [flag.code for flag in result.review_flags] == [
        flag.code for flag in gold.review_flags
    ]

    gold_global_supporting = {
        reference.name for reference in gold.global_supporting_processes
    }
    result_global_supporting = {
        reference.name for reference in result.global_supporting_processes
    }
    assert result_global_supporting == gold_global_supporting


def test_clearing_supporting_tcodes_are_not_promoted() -> None:
    result = _detect(
        INPUT_ROOT / "multi_l4" / "Clearing job aids",
        CLASSIFICATION_ROOT / "multi_l4" / "clearing_job_aids.classification.json",
    )
    primary_names = {
        candidate.primary_t_code_or_app.name
        for candidate in result.detected_candidates
        if candidate.primary_t_code_or_app is not None
    }

    assert "FAGLL03" not in primary_names
    assert "FBB1" not in primary_names
    assert {"FAGLL03", "FBB1"} == {
        reference.name for reference in result.global_supporting_processes
    }


def test_all_boundary_hints_stay_within_page_count() -> None:
    for input_dir, classification_path, _gold_path in [
        param.values for param in SCENARIOS
    ]:
        result = _detect(input_dir, classification_path)
        for candidate in [*result.detected_candidates, *result.rejected_candidates]:
            for hint in candidate.downstream_boundary_hints:
                pages = [
                    page
                    for page in [hint.start_page, hint.end_page, *hint.included_pages]
                    if page is not None
                ]
                assert all(1 <= page <= result.metadata.page_count for page in pages)


def _detect(input_dir: Path, classification_path: Path) -> L4CandidateDetectionResult:
    text = (input_dir / "text.txt").read_text(errors="replace")
    payload = json.loads((input_dir / "payload.json").read_text())
    classification_artifact = json.loads(classification_path.read_text())

    result = detect_l4_candidates(
        classification_artifact,
        text,
        payload,
    )
    return L4CandidateDetectionResult.model_validate(result)


def _candidate_summary(candidates):
    return [
        {
            "id": candidate.candidate_id,
            "type": candidate.candidate_type,
            "primary": (
                candidate.primary_t_code_or_app.name
                if candidate.primary_t_code_or_app is not None
                else None
            ),
            "should_generate_l4": candidate.should_generate_l4,
            "generation_priority": candidate.generation_priority,
            "pages": candidate.source_pages,
        }
        for candidate in candidates
    ]


def _rejected_summary(candidates):
    return [
        {
            "id": candidate.candidate_id,
            "type": candidate.candidate_type,
            "should_generate_l4": candidate.should_generate_l4,
            "generation_priority": candidate.generation_priority,
            "reason": (
                candidate.rejection_reason.code
                if candidate.rejection_reason is not None
                else None
            ),
        }
        for candidate in candidates
    ]
