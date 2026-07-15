"""Retry and fallback tests for support-context and L4 planning."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from modules.l4_taxonomy.contracts.support_context_and_l4_generation_plan import (
    SupportContextAndL4PlanResult,
)
from modules.l4_taxonomy.support_context_and_l4_generation_plan.main import (
    build_support_context_and_l4_plans,
)
from modules.l4_taxonomy.support_context_and_l4_generation_plan.service import (
    SupportContextAndL4PlanningService,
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


class FailThenPassPlanner:
    """Mock planner that fails once, then returns a valid structured result."""

    model_name = "fake-openai"

    def __init__(self, result: SupportContextAndL4PlanResult) -> None:
        self.result = result
        self.calls = 0

    def plan(self, **kwargs) -> SupportContextAndL4PlanResult:
        self.calls += 1
        if self.calls == 1:
            raise ValueError("malformed planning payload")
        assert kwargs["previous_error"] is not None
        return self.result


class AlwaysFailPlanner:
    """Mock planner that forces deterministic fallback."""

    model_name = "fake-openai"

    def __init__(self) -> None:
        self.calls = 0

    def plan(self, **kwargs) -> SupportContextAndL4PlanResult:
        self.calls += 1
        raise TimeoutError("provider timeout")


def test_planner_retries_validation_failure_and_accepts_repair() -> None:
    text, payload, boundary, diagnostics = _inputs()
    baseline = SupportContextAndL4PlanResult.model_validate(
        build_support_context_and_l4_plans(boundary, diagnostics, text, payload)
    )
    planner = FailThenPassPlanner(baseline)

    result = SupportContextAndL4PlanningService(
        settings=SimpleNamespace(support_context_and_l4_planning_ai_max_retries=1),
        planner=planner,
    ).build(
        boundary_artifact=boundary,
        boundary_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
    )

    assert planner.calls == 2
    assert result.metadata.used_ai is True
    assert result.metadata.fallback_used is False
    assert result.metadata.retry_count == 1
    assert result.generation_plans[0].candidate_id == "cfin-zfin60-business-validation-report"


def test_planner_falls_back_after_exhausted_retries() -> None:
    text, payload, boundary, diagnostics = _inputs()
    planner = AlwaysFailPlanner()

    result = SupportContextAndL4PlanningService(
        settings=SimpleNamespace(support_context_and_l4_planning_ai_max_retries=1),
        planner=planner,
    ).build(
        boundary_artifact=boundary,
        boundary_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
    )

    assert planner.calls == 2
    assert result.metadata.used_ai is False
    assert result.metadata.fallback_used is True
    assert result.diagnostics.ai_attempted is True
    assert result.diagnostics.fallback_reason is not None
    assert result.generation_plans[0].plan_status == "ready_for_generation"


def _inputs() -> tuple[str, dict, dict, dict]:
    return (
        (INPUT_DIR / "text.txt").read_text(errors="replace"),
        json.loads((INPUT_DIR / "payload.json").read_text()),
        json.loads(BOUNDARY_PATH.read_text()),
        json.loads(DIAGNOSTICS_PATH.read_text()),
    )
