"""Retry and fallback tests for primary/support boundary detection."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from modules.l4_taxonomy.contracts.primary_support_boundary_detection import (
    PrimarySupportBoundaryResult,
)
from modules.l4_taxonomy.primary_support_boundary_detection.main import (
    resolve_primary_support_and_boundaries,
)
from modules.l4_taxonomy.primary_support_boundary_detection.service import (
    PrimarySupportBoundaryService,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
INPUT_DIR = (
    REPO_ROOT
    / "input_examples"
    / "l4_candidate_detection"
    / "single_l4"
    / "CFIN ZFIN60 job Aid"
)
ROLE_PATH = (
    REPO_ROOT
    / "artifacts"
    / "source_document_role_classification"
    / "single_l4"
    / "cfin_zfin60_job_aid.classification.json"
)
CANDIDATE_PATH = (
    REPO_ROOT
    / "artifacts"
    / "l4_candidate_detection"
    / "single_l4"
    / "cfin_zfin60_job_aid.candidates.json"
)
DIAGNOSTICS_PATH = (
    REPO_ROOT
    / "artifacts"
    / "l4_candidate_detection"
    / "single_l4"
    / "cfin_zfin60_job_aid.diagnostics.json"
)


class FailThenPassResolver:
    """Mock resolver that fails once, then returns a valid structured result."""

    model_name = "fake-openai"

    def __init__(self, result: PrimarySupportBoundaryResult) -> None:
        self.result = result
        self.calls = 0

    def resolve(self, **kwargs) -> PrimarySupportBoundaryResult:
        self.calls += 1
        if self.calls == 1:
            raise ValueError("malformed boundary payload")
        assert kwargs["previous_error"] is not None
        return self.result


class AlwaysFailResolver:
    """Mock resolver that forces deterministic fallback."""

    model_name = "fake-openai"

    def __init__(self) -> None:
        self.calls = 0

    def resolve(self, **kwargs) -> PrimarySupportBoundaryResult:
        self.calls += 1
        raise TimeoutError("provider timeout")


def test_boundary_resolver_retries_validation_failure_and_accepts_repair() -> None:
    text, payload, role, candidate, diagnostics = _inputs()
    baseline = PrimarySupportBoundaryResult.model_validate(
        resolve_primary_support_and_boundaries(role, candidate, diagnostics, text, payload)
    )
    resolver = FailThenPassResolver(baseline)

    result = PrimarySupportBoundaryService(
        settings=SimpleNamespace(primary_support_boundary_ai_max_retries=1),
        boundary_resolver=resolver,
    ).resolve(
        classification_artifact=role,
        candidate_artifact=candidate,
        diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
    )

    assert resolver.calls == 2
    assert result.metadata.used_ai is True
    assert result.metadata.fallback_used is False
    assert result.metadata.retry_count == 1
    assert result.candidate_resolutions[0].candidate_id == (
        "cfin-zfin60-business-validation-report"
    )


def test_boundary_resolver_falls_back_after_exhausted_retries() -> None:
    text, payload, role, candidate, diagnostics = _inputs()
    resolver = AlwaysFailResolver()

    result = PrimarySupportBoundaryService(
        settings=SimpleNamespace(primary_support_boundary_ai_max_retries=1),
        boundary_resolver=resolver,
    ).resolve(
        classification_artifact=role,
        candidate_artifact=candidate,
        diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
    )

    assert resolver.calls == 2
    assert result.metadata.used_ai is False
    assert result.metadata.fallback_used is True
    assert result.diagnostics.ai_attempted is True
    assert result.candidate_resolutions[0].candidate_status == "confirmed"


def _inputs() -> tuple[str, dict, dict, dict, dict]:
    return (
        (INPUT_DIR / "text.txt").read_text(errors="replace"),
        json.loads((INPUT_DIR / "payload.json").read_text()),
        json.loads(ROLE_PATH.read_text()),
        json.loads(CANDIDATE_PATH.read_text()),
        json.loads(DIAGNOSTICS_PATH.read_text()),
    )
