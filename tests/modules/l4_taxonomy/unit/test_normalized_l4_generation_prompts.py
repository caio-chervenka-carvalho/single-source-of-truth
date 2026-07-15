"""Prompt-budget tests for normalized L4 generation."""

from __future__ import annotations

from normalized_l4_generation_helpers import INPUT_ROOT, good_ai_output, scenario_inputs

from modules.l4_taxonomy.normalized_l4_generation.inventory import build_generation_inventory
from modules.l4_taxonomy.normalized_l4_generation.prompts import (
    PROMPT_MAX_CHARS,
    build_human_prompt,
)
from modules.l4_taxonomy.normalized_l4_generation.validators import (
    build_quality_validation,
    validate_normalized_l4_generation_inputs,
)


def test_single_l4_prompt_stays_under_provider_budget_without_truncation() -> None:
    plan, diagnostics, text, payload = scenario_inputs(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )
    parsed = validate_normalized_l4_generation_inputs(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
    )
    inventory = build_generation_inventory(
        plan_result=parsed.plan_result,
        diagnostics=parsed.diagnostics,
        document_text=text,
        payload=payload,
    )
    package = inventory.eligible_packages[0]

    prompt = build_human_prompt(package=package)

    assert len(prompt) <= PROMPT_MAX_CHARS
    assert "Provider prompt truncated" not in prompt
    required_ids = {item.item_id for item in package.required_source_items}
    missing_required_ids = [item_id for item_id in sorted(required_ids) if item_id not in prompt]
    assert not missing_required_ids
    assert "Selected " in prompt
    assert "Planned L4 operational images" in prompt
    assert "Planned support/reference images" in prompt
    assert "image_022" in prompt
    assert "image_002" in prompt


def test_table_required_item_prefers_table_context_evidence() -> None:
    package = _single_l4_package()

    table_item = next(
        item for item in package.required_source_items if item.item_id == "zfin60-difference-review"
    )

    assert table_item.traceability.source_pages == [5, 6]
    assert "Cargill corporate logo" not in table_item.summary
    assert "Excel-style spreadsheet" in table_item.summary


def test_planned_table_registry_satisfies_table_coverage() -> None:
    package = _single_l4_package()
    ai_output = good_ai_output(package)
    ai_output.coverage_items = [
        item
        for item in ai_output.coverage_items
        if item.source_reference_id != "zfin60-difference-review"
    ]

    quality, _flags = build_quality_validation(
        ai_output=ai_output,
        package=package,
        normalized_text=ai_output.l4_normalized_text,
        repair_attempt_count=0,
    )

    table_coverage = next(
        item
        for item in quality.coverage_report
        if item.source_reference_id == "zfin60-difference-review"
    )
    assert table_coverage.status == "rewritten"
    assert not [
        finding
        for finding in quality.completeness.findings
        if finding.generated_content_reference == "zfin60-difference-review"
    ]


def test_support_sections_are_rejected_from_l4_body() -> None:
    package = _single_l4_package()
    ai_output = good_ai_output(package)
    ai_output.l4_normalized_text += "\n\n## Purpose\nThis belongs in support_information."

    quality, flags = build_quality_validation(
        ai_output=ai_output,
        package=package,
        normalized_text=ai_output.l4_normalized_text,
        repair_attempt_count=0,
    )

    assert quality.procedure_integrity.status == "failed"
    assert any(
        "support-information heading" in finding.message
        for finding in quality.procedure_integrity.findings
    )
    assert any(flag.code == "procedure_validation_failed" for flag in flags)


def test_support_reference_images_are_not_required_in_l4_body() -> None:
    package = _single_l4_package()
    ai_output = good_ai_output(package)
    placed_image_ids = {placement.image_id for placement in ai_output.image_placements}
    support_image_item = next(
        item for item in package.required_source_items if item.item_id == "image_002"
    )

    quality, _flags = build_quality_validation(
        ai_output=ai_output,
        package=package,
        normalized_text=ai_output.l4_normalized_text,
        repair_attempt_count=0,
    )

    assert support_image_item.required is False
    assert "image_002" not in placed_image_ids
    assert quality.image_placement.status == "passed"
    assert quality.validation_passed is True


def test_support_reference_images_are_rejected_when_placed_in_l4_body() -> None:
    package = _single_l4_package()
    ai_output = good_ai_output(package)
    support_image = next(image for image in package.planned_images if image.image_id == "image_002")
    ai_output.image_placements.append(
        ai_output.image_placements[0].model_copy(
            update={
                "image_id": "image_002",
                "placeholder": "{{image_002}}",
                "surrounding_instruction": support_image.instructional_purpose,
            }
        )
    )
    ai_output.l4_normalized_text += "\n\n{{image_002}}"

    quality, flags = build_quality_validation(
        ai_output=ai_output,
        package=package,
        normalized_text=ai_output.l4_normalized_text,
        repair_attempt_count=0,
    )

    assert quality.image_placement.status == "failed"
    assert any(
        "Support/reference image image_002" in finding.message
        for finding in quality.image_placement.findings
    )
    assert any(flag.code == "image_context_mismatch" for flag in flags)


def test_source_document_reference_language_is_rejected_from_user_facing_text() -> None:
    package = _single_l4_package()
    ai_output = good_ai_output(package)
    ai_output.l4_normalized_text += (
        "\n\nThe provided evidence does not identify the first-time access options."
    )
    ai_output.exceptions_and_troubleshooting.normalized_text = (
        "The source states that first-time access has a couple of options, but the "
        "source document does not include the option details."
    )

    quality, flags = build_quality_validation(
        ai_output=ai_output,
        package=package,
        normalized_text=ai_output.l4_normalized_text,
        repair_attempt_count=0,
    )

    assert quality.procedure_integrity.status == "failed"
    messages = [finding.message for finding in quality.procedure_integrity.findings]
    assert any("provided evidence" in message for message in messages)
    assert any("source document" in message for message in messages)
    assert any(flag.code == "procedure_validation_failed" for flag in flags)


def test_business_source_system_language_is_allowed_in_user_facing_text() -> None:
    package = _single_l4_package()
    ai_output = good_ai_output(package)
    ai_output.l4_normalized_text += (
        "\n\nCompare the source system TCX values against the CFIN target values."
    )
    ai_output.sub_process_general_concepts.normalized_text = (
        "CFIN receives replicated values from source TCX instances and supports validation "
        "against the CFIN target values."
    )

    quality, _flags = build_quality_validation(
        ai_output=ai_output,
        package=package,
        normalized_text=ai_output.l4_normalized_text,
        repair_attempt_count=0,
    )

    assert quality.validation_passed is True


def test_training_reference_prompt_uses_reference_guide_mode() -> None:
    package = _training_reference_package()

    prompt = build_human_prompt(package=package)

    assert len(prompt) <= PROMPT_MAX_CHARS
    assert "- generation_mode: reference_guide" in prompt
    assert "Do not invent transaction navigation" in prompt
    assert "Planned guide sections" in prompt


def test_training_reference_quality_adds_review_warning() -> None:
    package = _training_reference_package()
    ai_output = good_ai_output(package)

    quality, flags = build_quality_validation(
        ai_output=ai_output,
        package=package,
        normalized_text=ai_output.l4_normalized_text,
        repair_attempt_count=0,
    )

    assert quality.validation_passed is True
    assert quality.procedure_integrity.status == "warning"
    assert any(flag.code == "human_review_required" for flag in flags)


def test_sibling_boundary_references_are_allowed_when_explicitly_separate() -> None:
    f13_package = _multi_l4_package("clearing-automatic-f13")
    f13_output = good_ai_output(f13_package)
    f13_output.l4_normalized_text += (
        "\n\nIf the activity is manual clearing instead, use F-03 rather than this "
        "F.13 procedure."
    )

    f13_quality, _flags = build_quality_validation(
        ai_output=f13_output,
        package=f13_package,
        normalized_text=f13_output.l4_normalized_text,
        repair_attempt_count=0,
    )

    fb02_package = _multi_l4_package("clearing-assignment-correction-fb02")
    fb02_output = good_ai_output(fb02_package)
    fb02_output.l4_normalized_text += (
        "\n\nAny later clearing in F.13 is a separate clearing activity."
    )

    fb02_quality, _flags = build_quality_validation(
        ai_output=fb02_output,
        package=fb02_package,
        normalized_text=fb02_output.l4_normalized_text,
        repair_attempt_count=0,
    )

    assert f13_quality.validation_passed is True
    assert fb02_quality.validation_passed is True


def _single_l4_package():
    plan, diagnostics, text, payload = scenario_inputs(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )
    parsed = validate_normalized_l4_generation_inputs(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
    )
    inventory = build_generation_inventory(
        plan_result=parsed.plan_result,
        diagnostics=parsed.diagnostics,
        document_text=text,
        payload=payload,
    )
    return inventory.eligible_packages[0]


def _multi_l4_package(candidate_id: str):
    plan, diagnostics, text, payload = scenario_inputs(
        "multi_l4",
        "clearing_job_aids",
        INPUT_ROOT / "multi_l4" / "Clearing job aids",
    )
    parsed = validate_normalized_l4_generation_inputs(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
    )
    inventory = build_generation_inventory(
        plan_result=parsed.plan_result,
        diagnostics=parsed.diagnostics,
        document_text=text,
        payload=payload,
    )
    return next(
        package for package in inventory.eligible_packages if package.candidate_id == candidate_id
    )


def _training_reference_package():
    plan, diagnostics, text, payload = scenario_inputs(
        "training_reference",
        "a100_slide_deck",
        INPUT_ROOT / "training_reference" / "A100 slide deck",
    )
    parsed = validate_normalized_l4_generation_inputs(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
    )
    inventory = build_generation_inventory(
        plan_result=parsed.plan_result,
        diagnostics=parsed.diagnostics,
        document_text=text,
        payload=payload,
    )
    return inventory.eligible_packages[0]
