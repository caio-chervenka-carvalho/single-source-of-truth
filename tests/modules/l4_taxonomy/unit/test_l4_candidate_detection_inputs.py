"""Input validation tests for L4 candidate detection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modules.l4_taxonomy.l4_candidate_detection.exceptions import (
    CandidateDetectionInputError,
)
from modules.l4_taxonomy.l4_candidate_detection.main import detect_l4_candidates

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


def test_missing_classification_artifact_fails_fast() -> None:
    text, payload, _classification = _inputs()

    with pytest.raises(CandidateDetectionInputError, match="classification_artifact"):
        detect_l4_candidates(
            {},
            text,
            payload,
        )


def test_empty_document_text_fails_fast() -> None:
    _text, payload, classification = _inputs()

    with pytest.raises(CandidateDetectionInputError, match="document_text cannot be empty"):
        detect_l4_candidates(
            classification,
            "",
            payload,
        )


def test_payload_document_mismatch_fails_fast() -> None:
    text, payload, classification = _inputs()
    payload["document_id"] = "wrong-document"

    with pytest.raises(CandidateDetectionInputError, match="document_id"):
        detect_l4_candidates(
            classification,
            text,
            payload,
        )


def test_malformed_classification_artifact_fails_fast() -> None:
    text, payload, _classification = _inputs()

    with pytest.raises(CandidateDetectionInputError, match="approved source-role contract"):
        detect_l4_candidates(
            {"schema_version": "wrong"},
            text,
            payload,
        )


def test_public_api_can_be_called_directly_and_returns_dict() -> None:
    text, payload, classification = _inputs()

    result = detect_l4_candidates(classification, text, payload)

    assert isinstance(result, dict)
    assert result["schema_version"] == "l4_candidate_detection.v1"
    assert result["document_id"] == "CFIN ZFIN60 job Aid"
    assert result["detected_candidates"][0]["candidate_id"] == (
        "cfin-zfin60-business-validation-report"
    )


def _inputs() -> tuple[str, dict, dict]:
    return (
        (INPUT_DIR / "text.txt").read_text(errors="replace"),
        json.loads((INPUT_DIR / "payload.json").read_text()),
        json.loads(CLASSIFICATION_PATH.read_text()),
    )
