"""Validate draft gold-output placeholders for L4 candidate detection."""

import json
from pathlib import Path

import pytest

from modules.l4_taxonomy.contracts.l4_candidate_detection import (
    L4CandidateDetectionResult,
    OutputStatus,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
GOLD_DIR = REPO_ROOT / "gold_outputs" / "l4_candidate_detection"
EXPECTED_GOLD_PATHS = [
    GOLD_DIR / "single_l4" / "cfin_zfin60_job_aid.expected.json",
    GOLD_DIR / "multi_l4" / "clearing_job_aids.expected.json",
    GOLD_DIR / "training_reference" / "a100_slide_deck.expected.json",
    GOLD_DIR / "workshop_weak_source" / "bsr_control_2_crp_process.expected.json",
]


@pytest.mark.parametrize("gold_path", EXPECTED_GOLD_PATHS, ids=lambda path: path.name)
def test_gold_placeholder_exists_and_validates(gold_path: Path) -> None:
    data = json.loads(gold_path.read_text())
    result = L4CandidateDetectionResult.model_validate(data)

    assert result.status == OutputStatus.DRAFT_REQUIRES_MANUAL_REVIEW
    assert result.schema_version == "l4_candidate_detection.v1"


@pytest.mark.parametrize("gold_path", EXPECTED_GOLD_PATHS, ids=lambda path: path.name)
def test_gold_placeholder_is_marked_for_manual_review(gold_path: Path) -> None:
    result = L4CandidateDetectionResult.model_validate_json(gold_path.read_text())

    assert any("requires manual" in note.lower() for note in result.metadata.notes)


def test_gold_placeholder_folder_structure_is_complete() -> None:
    assert all(path.exists() for path in EXPECTED_GOLD_PATHS)
