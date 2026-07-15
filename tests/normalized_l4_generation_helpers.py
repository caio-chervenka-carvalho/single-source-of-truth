"""Shared test helpers for normalized L4 generation."""

from __future__ import annotations

import json
from pathlib import Path

from modules.l4_taxonomy.contracts.normalized_l4_generation import CoverageStatus
from modules.l4_taxonomy.contracts.support_context_and_l4_generation_plan import (
    SourceTraceability,
)
from modules.l4_taxonomy.normalized_l4_generation.ai_models import (
    AICoverageItem,
    AIGeneratedClaim,
    AIImagePlacement,
    AISectionOutput,
    NormalizedL4AIOutput,
)
from modules.l4_taxonomy.normalized_l4_generation.inventory import (
    is_l4_instructional_image,
    is_reference_guide_package,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOT = REPO_ROOT / "input_examples" / "l4_candidate_detection"
PLAN_ROOT = REPO_ROOT / "artifacts" / "support_context_and_l4_generation_plan"


class GoodFakeGenerator:
    """Structured fake that returns complete normalized L4 output."""

    model_name = "fake-openai"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, *, package, **kwargs) -> NormalizedL4AIOutput:
        self.calls += 1
        return good_ai_output(package)


class FailThenGoodGenerator(GoodFakeGenerator):
    """Fake generator that raises once, then succeeds."""

    def generate(self, *, package, **kwargs) -> NormalizedL4AIOutput:
        self.calls += 1
        if self.calls == 1:
            raise ValueError("malformed json")
        return good_ai_output(package)


class MissingThenRepairGenerator(GoodFakeGenerator):
    """Fake generator that misses images once, then repairs."""

    def generate(self, *, package, validation_findings=None, **kwargs) -> NormalizedL4AIOutput:
        self.calls += 1
        output = good_ai_output(package)
        if not validation_findings:
            output.image_placements.clear()
            output.coverage_items = [
                item
                for item in output.coverage_items
                if not item.source_reference_id.startswith("image_")
            ]
        return output


class AlwaysFailGenerator:
    """Fake generator that always fails."""

    model_name = "fake-openai"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, **kwargs) -> NormalizedL4AIOutput:
        self.calls += 1
        raise TimeoutError("provider timeout")


def scenario_inputs(scenario: str, slug: str, input_dir: Path) -> tuple[dict, dict, str, dict]:
    plan = json.loads((PLAN_ROOT / scenario / f"{slug}.plan.json").read_text())
    diagnostics = json.loads((PLAN_ROOT / scenario / f"{slug}.diagnostics.json").read_text())
    text = (input_dir / "text.txt").read_text(errors="replace")
    payload = json.loads((input_dir / "payload.json").read_text())
    return plan, diagnostics, text, payload


def good_ai_output(package) -> NormalizedL4AIOutput:
    plan = package.generation_plan
    context_ids = [
        item.item_id
        for item in package.required_source_items
        if item.item_id.startswith("ctx-")
    ]
    step_ids = [step.step_group_id for step in plan.procedure_outline]
    image_placements = [
        AIImagePlacement(
            image_id=image.image_id,
            placeholder=image.image_placeholder
            or package.image_inventory[image.image_id].placeholder,
            surrounding_instruction=image.instructional_purpose,
            placement_rationale="Placed at the planned semantic target.",
            source_traceability=SourceTraceability(
                source_pages=[image.source_page],
                image_ids=[image.image_id],
                image_placeholders=[
                    image.image_placeholder
                    or package.image_inventory[image.image_id].placeholder
                ],
            ),
        )
        for image in package.planned_images
        if is_l4_instructional_image(image)
    ]
    if is_reference_guide_package(package):
        lines = [
            f"# {plan.proposed_title}",
            "",
            "## Guidance",
            f"Use this guide to understand {plan.primary_action or plan.proposed_title}.",
        ]
        for item in package.required_source_items[:6]:
            lines.append(f"- {item.summary}")
    else:
        primary_name = (
            plan.primary_t_code_or_app.name
            if plan.primary_t_code_or_app is not None
            else "the approved application"
        )
        lines = [f"Use {primary_name} to {plan.primary_action or plan.proposed_title}."]
        for step in plan.procedure_outline:
            lines.append(f"Step {step.sequence}: {step.objective} {step.instruction_intent}")
            for image in image_placements:
                if image.image_id in step.required_image_ids:
                    lines.append(image.placeholder)
        if plan.validation_context_block_ids:
            lines.append("Validate the output using the planned validation evidence.")
    l4_trace = plan.source_traceability
    l4_image_ids = {
        image.image_id
        for image in package.planned_images
        if is_l4_instructional_image(image)
    }
    coverage_items = []
    for item in package.required_source_items:
        intentionally_excluded = item.item_type == "image" and item.item_id not in l4_image_ids
        coverage_items.append(
            AICoverageItem(
                source_reference_id=item.item_id,
                status=(
                    CoverageStatus.INTENTIONALLY_EXCLUDED.value
                    if intentionally_excluded
                    else CoverageStatus.REWRITTEN.value
                ),
                generated_content_reference=(
                    "support_information"
                    if intentionally_excluded
                    else "l4_information.normalized_text"
                ),
                explanation=(
                    "Support/reference visual retained outside the executable L4 body."
                    if intentionally_excluded
                    else "Represented in the normalized draft."
                ),
            )
        )
    return NormalizedL4AIOutput(
        l4_title=plan.proposed_title,
        introduction_purpose=AISectionOutput(
            normalized_text=(
                f"This L4 explains when and why to "
                f"{plan.primary_action or plan.proposed_title}."
            ),
            context_block_ids=plan.purpose_context_block_ids,
            source_traceability=l4_trace,
        ),
        sub_process_general_concepts=AISectionOutput(
            normalized_text=f"The procedure remains focused on {plan.proposed_title}.",
            context_block_ids=[
                *plan.prerequisite_context_block_ids,
                *plan.dependency_context_block_ids,
                *plan.role_context_block_ids,
            ],
            source_traceability=l4_trace,
        ),
        exceptions_and_troubleshooting=AISectionOutput(
            normalized_text=(
                "Use the planned troubleshooting, validation, and warning evidence where "
                "applicable."
            ),
            context_block_ids=[
                *plan.troubleshooting_context_block_ids,
                *plan.warning_context_block_ids,
                *plan.exception_context_block_ids,
            ],
            source_traceability=l4_trace,
        ),
        appendix=AISectionOutput(
            normalized_text="Related references are retained from the approved generation plan.",
            context_block_ids=plan.appendix_context_block_ids,
            source_traceability=l4_trace,
        ),
        l4_normalized_text="\n\n".join(lines),
        l4_context_block_ids=context_ids,
        l4_source_traceability=l4_trace,
        image_placements=image_placements,
        covered_context_block_ids=context_ids,
        covered_step_group_ids=step_ids,
        coverage_items=coverage_items,
        generated_claims=[
            AIGeneratedClaim(
                claim_text=f"The L4 action is {plan.primary_action or plan.proposed_title}.",
                generated_content_reference="l4_information.normalized_text",
                source_traceability=l4_trace,
                supported=True,
                support_rationale="The claim comes from the approved generation plan.",
            )
        ],
        warnings_or_uncertainties=[],
    )
