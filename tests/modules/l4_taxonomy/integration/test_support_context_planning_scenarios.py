"""Scenario tests for support-context classification and L4 planning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modules.l4_taxonomy.contracts.support_context_and_l4_generation_plan import (
    PlanningResultStatus,
    PlanStatus,
    SupportContextAndL4PlanResult,
)
from modules.l4_taxonomy.support_context_and_l4_generation_plan.main import (
    build_support_context_and_l4_plans,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
INPUT_ROOT = REPO_ROOT / "input_examples" / "l4_candidate_detection"
BOUNDARY_ROOT = REPO_ROOT / "artifacts" / "primary_support_boundary_detection"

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
def test_support_context_planning_scenarios_validate(
    scenario: str,
    slug: str,
    input_dir: Path,
) -> None:
    result = _build(scenario, slug, input_dir)

    assert result.schema_version == "support_context_and_l4_generation_plan.v1"
    assert result.metadata.page_count > 0
    assert result.traceability_summary.candidate_context_count == len(result.candidate_contexts)
    assert result.traceability_summary.generation_plan_count == len(result.generation_plans)


def test_single_l4_plans_zfin60_content_and_visuals() -> None:
    result = _build(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )

    assert result.planning_status == PlanningResultStatus.COMPLETED
    assert len(result.generation_plans) == 1
    plan = result.generation_plans[0]
    assert plan.plan_status == PlanStatus.READY_FOR_GENERATION
    assert plan.primary_t_code_or_app is not None
    assert plan.primary_t_code_or_app.name == "ZFIN60"
    assert plan.purpose_context_block_ids
    assert plan.procedure_outline
    assert plan.validation_context_block_ids
    assert any(image.include for image in plan.images_to_include)
    assert all(
        block.traceability.source_pages for block in result.candidate_contexts[0].context_blocks
    )


def test_multi_l4_creates_four_independent_plans_and_reconciles_shared_pages() -> None:
    result = _build(
        "multi_l4",
        "clearing_job_aids",
        INPUT_ROOT / "multi_l4" / "Clearing job aids",
    )

    plan_ids = {plan.candidate_id for plan in result.generation_plans}
    assert plan_ids == {
        "clearing-automatic-f13",
        "clearing-assignment-correction-fb02",
        "clearing-manual-gl-f03",
        "clearing-charge-off-write-off-difference",
    }
    assert "clearing-fagll03-investigation-support" not in plan_ids
    assert "clearing-fbb1-journal-support" not in plan_ids
    assert all(
        plan.plan_status == PlanStatus.READY_FOR_GENERATION
        for plan in result.generation_plans
    )

    shared_ids = {item.shared_context_id for item in result.shared_context_registry}
    assert {"shared-page-7", "shared-page-13", "shared-page-22"}.issubset(shared_ids)

    manual_context = _candidate_context(result, "clearing-manual-gl-f03")
    chargeoff_context = _candidate_context(result, "clearing-charge-off-write-off-difference")
    manual_page_22 = [
        block
        for block in manual_context.context_blocks
        if 22 in block.traceability.source_pages
        and block.intended_l4_usage != "exclude_from_l4"
    ]
    chargeoff_page_22 = [
        block
        for block in chargeoff_context.context_blocks
        if 22 in block.traceability.source_pages
        and block.intended_l4_usage != "exclude_from_l4"
    ]
    assert any("Other ways to use F-03" in (block.source_excerpt or "") for block in manual_page_22)
    assert any("Display Document" in (block.source_excerpt or "") for block in chargeoff_page_22)
    assert not any(
        "Other ways to use F-03" in (block.source_excerpt or "")
        for block in chargeoff_page_22
    )


def test_training_reference_records_missing_steps_without_ready_plan() -> None:
    result = _build(
        "training_reference",
        "a100_slide_deck",
        INPUT_ROOT / "training_reference" / "A100 slide deck",
    )

    assert result.planning_status == PlanningResultStatus.REQUIRES_REVIEW
    assert len(result.generation_plans) == 2
    assert all(
        plan.plan_status != PlanStatus.READY_FOR_GENERATION
        for plan in result.generation_plans
    )
    assert all(plan.missing_information for plan in result.generation_plans)
    assert all(not plan.procedure_outline for plan in result.generation_plans)


def test_workshop_weak_source_has_no_unsupported_generation_plan() -> None:
    result = _build(
        "workshop_weak_source",
        "bsr_control_2_crp_process",
        INPUT_ROOT / "workshop_weak_source" / "BSR – Control 2 & CRP Process",
    )

    assert result.planning_status == PlanningResultStatus.REQUIRES_REVIEW
    assert result.generation_plans == []
    assert result.candidate_contexts[0].plan_status == PlanStatus.NO_PLAN
    assert result.candidate_contexts[0].missing_information
    assert any(
        block.context_type == "insufficient_evidence"
        for block in result.candidate_contexts[0].context_blocks
    )


def _build(scenario: str, slug: str, input_dir: Path) -> SupportContextAndL4PlanResult:
    boundary = json.loads((BOUNDARY_ROOT / scenario / f"{slug}.boundaries.json").read_text())
    diagnostics = json.loads((BOUNDARY_ROOT / scenario / f"{slug}.diagnostics.json").read_text())
    text = (input_dir / "text.txt").read_text(errors="replace")
    payload = json.loads((input_dir / "payload.json").read_text())
    result = build_support_context_and_l4_plans(
        boundary,
        diagnostics,
        text,
        payload,
    )
    return SupportContextAndL4PlanResult.model_validate(result)


def _candidate_context(result: SupportContextAndL4PlanResult, candidate_id: str):
    for context in result.candidate_contexts:
        if context.candidate_id == candidate_id:
            return context
    raise AssertionError(f"Missing candidate context {candidate_id}.")
