"""Retry and fallback tests for L4 candidate detection."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from modules.l4_taxonomy.contracts.l4_candidate_detection import (
    L4CandidateDetectionResult,
    OutputStatus,
)
from modules.l4_taxonomy.l4_candidate_detection.service import L4CandidateDetectionService

REPO_ROOT = Path(__file__).resolve().parents[4]
INPUT_DIR = (
    REPO_ROOT
    / "input_examples"
    / "l4_candidate_detection"
    / "single_l4"
    / "CFIN ZFIN60 job Aid"
)
CLASSIFICATION_PATH = (
    REPO_ROOT
    / "artifacts"
    / "source_document_role_classification"
    / "single_l4"
    / "cfin_zfin60_job_aid.classification.json"
)
GOLD_PATH = (
    REPO_ROOT
    / "gold_outputs"
    / "l4_candidate_detection"
    / "single_l4"
    / "cfin_zfin60_job_aid.expected.json"
)


class FailThenPassDetector:
    """Mock detector that fails once, then returns a valid structured result."""

    model_name = "fake-openai"

    def __init__(self, result: L4CandidateDetectionResult) -> None:
        self.result = result
        self.calls = 0

    def detect(self, **kwargs) -> L4CandidateDetectionResult:
        self.calls += 1
        if self.calls == 1:
            raise ValueError("malformed candidate payload")
        assert kwargs["previous_error"] is not None
        return self.result


class AlwaysFailDetector:
    """Mock detector that forces deterministic fallback after retries."""

    model_name = "fake-openai"

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, **kwargs) -> L4CandidateDetectionResult:
        self.calls += 1
        raise TimeoutError("provider timeout")


def test_candidate_detector_retries_validation_failure_and_accepts_repair() -> None:
    text, payload, classification = _inputs()
    detector = FailThenPassDetector(
        L4CandidateDetectionResult.model_validate_json(GOLD_PATH.read_text())
    )

    result = L4CandidateDetectionResult.model_validate(
        L4CandidateDetectionService(
            settings=SimpleNamespace(candidate_detection_ai_max_retries=1),
            llm_detector=detector,
        ).detect(
            classification_artifact=classification,
            document_text=text,
            payload=payload,
        )
    )

    assert detector.calls == 2
    assert result.status == OutputStatus.IMPLEMENTATION_OUTPUT
    assert result.detected_candidates[0].candidate_id == "cfin-zfin60-business-validation-report"
    assert any("used_ai=True" in note for note in result.metadata.notes)


def test_candidate_detector_falls_back_after_exhausted_retries() -> None:
    text, payload, classification = _inputs()
    detector = AlwaysFailDetector()

    result = L4CandidateDetectionResult.model_validate(
        L4CandidateDetectionService(
            settings=SimpleNamespace(candidate_detection_ai_max_retries=1),
            llm_detector=detector,
        ).detect(
            classification_artifact=classification,
            document_text=text,
            payload=payload,
        )
    )

    assert detector.calls == 2
    assert result.detected_candidates[0].candidate_id == "cfin-zfin60-business-validation-report"
    assert any("fallback" in note.lower() for note in result.metadata.notes)


def _inputs() -> tuple[str, dict, dict]:
    return (
        (INPUT_DIR / "text.txt").read_text(errors="replace"),
        json.loads((INPUT_DIR / "payload.json").read_text()),
        json.loads(CLASSIFICATION_PATH.read_text()),
    )
