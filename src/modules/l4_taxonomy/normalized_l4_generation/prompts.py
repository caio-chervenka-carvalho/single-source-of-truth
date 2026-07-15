"""Prompt text for normalized L4 generation."""

from __future__ import annotations

import json
import re

from .inventory import (
    CandidateGenerationPackage,
    is_l4_instructional_image,
    is_reference_guide_package,
)

PROMPT_MAX_CHARS = 50_000
PROMPT_CONTEXT_BLOCK_LIMIT = 40
PROMPT_SOURCE_PAGE_LIMIT = 8
PROMPT_CONTEXT_SUMMARY_LIMIT = 120
PROMPT_CONTEXT_EXCERPT_LIMIT = 120
PROMPT_REQUIRED_SUMMARY_LIMIT = 110
PROMPT_STEP_TEXT_LIMIT = 150
PROMPT_IMAGE_DESCRIPTION_LIMIT = 140
PROMPT_IMAGE_PURPOSE_LIMIT = 110
PROMPT_SOURCE_PAGE_EXCERPT_LIMIT = 260
PROMPT_EXISTING_OUTPUT_LIMIT = 8_000

SYSTEM_PROMPT = """You generate one normalized L4 job-aid JSON draft from approved SST
planning evidence.

Return only structured output that validates against the NormalizedL4AIOutput schema.

Rules:
- Generate exactly one output for the candidate. In l4_procedure mode, generate one operational
  action. In reference_guide mode, generate one practical reference guide without inventing
  executable transaction steps.
- Use only the provided source evidence, context blocks, plan, image descriptions, and tables.
- Preserve required context, inputs, warnings, validations, expected results, decision points,
  and troubleshooting.
- Do not invent SAP fields, buttons, roles, prerequisites, error meanings, support resources,
  or outcomes.
- Write all user-facing prose as a standalone guide. Do not mention source documents, source files,
  provided evidence, supplied evidence, page excerpts, or what the evidence/source did or did not
  say.
- It is acceptable to use business terms such as source system, source TCX, or source logical
  system when those are part of the procedure.
- When details are incomplete, write bounded conditional guide language using only known facts, or
  put uncertainty in warnings_or_uncertainties. Do not narrate missing evidence in the guide text.
- Do not merge sibling L4 processes into this output.
- Insert each planned L4 operational image placeholder exactly once in l4_normalized_text.
- Place only L4 operational step images in l4_normalized_text.
- Do not place support, role/context, warning/reference, appendix, logo, or non-instructional
  image placeholders in l4_normalized_text.
- Use image descriptions to write clearer instructions, but do not copy raw VLM prose unless
  uncertainty matters.
- Populate introduction_purpose, sub_process_general_concepts, exceptions_and_troubleshooting,
  and appendix only in their structured support fields.
- Do not duplicate support-field sections inside l4_normalized_text.
- Mark unsupported or uncertain content in warnings_or_uncertainties instead of forcing a decision.
- Every substantive claim must include source traceability in generated_claims.
- Every required context block, step group, image, and table must be represented in coverage output.
"""


def build_human_prompt(
    *,
    package: CandidateGenerationPackage,
    previous_error: str | None = None,
    validation_findings: list[str] | None = None,
    existing_output: dict | None = None,
) -> str:
    """Build a compact candidate-scoped prompt."""

    previous = ""
    if previous_error:
        previous = (
            "\nPrevious invalid output or provider error:\n"
            f"{previous_error}\n"
            "Repair the schema and content using only the provided evidence.\n"
        )
    findings = ""
    if validation_findings:
        findings = (
            "\nValidation findings that must be repaired:\n"
            + "\n".join(f"- {finding}" for finding in validation_findings[:30])
            + "\n"
        )
    existing = ""
    if existing_output:
        existing = (
            "\nExisting structured draft to repair. Preserve valid content and repair only "
            "failed areas:\n"
            f"{json.dumps(existing_output, ensure_ascii=False)[:PROMPT_EXISTING_OUTPUT_LIMIT]}\n"
        )

    plan = package.generation_plan
    reference_guide_mode = is_reference_guide_package(package)
    generation_mode = "reference_guide" if reference_guide_mode else "l4_procedure"
    primary = (
        plan.primary_t_code_or_app.model_dump(mode="json")
        if plan.primary_t_code_or_app
        else None
    )
    context_blocks = _selected_context_blocks(package)
    relevant_context_count = _generation_relevant_context_count(package)
    context_lines = "\n".join(_context_line(block) for block in context_blocks)
    step_lines = "\n".join(
        _step_line(step) for step in sorted(plan.procedure_outline, key=lambda item: item.sequence)
    )
    section_lines = (
        "\n".join(
            _section_line(section)
            for section in sorted(plan.section_sequence, key=lambda item: item.sequence)
        )
        if reference_guide_mode
        else ""
    )
    l4_images = [image for image in package.planned_images if is_l4_instructional_image(image)]
    support_images = [
        image for image in package.planned_images if not is_l4_instructional_image(image)
    ]
    image_lines = "\n".join(_image_line(package, image) for image in l4_images)
    support_image_lines = "\n".join(
        _image_line(package, image) for image in support_images
    )
    table_lines = "\n".join(
        "- "
        f"{table.table_id}: page={table.source_page}; placement={table.placement_type.value}; "
        f"target_section={table.target_section_id}; target_step={table.target_step_group_id}; "
        f"purpose={table.instructional_purpose!r}"
        for table in package.planned_tables
    )
    source_pages = _selected_source_pages(package, context_blocks)
    source_lines = "\n".join(
        "- "
        f"page {page.page_number} ({page.source_unit_id}): "
        f"{_compact(page.text, limit=PROMPT_SOURCE_PAGE_EXCERPT_LIMIT)!r}"
        for page in source_pages
    )
    required_items = "\n".join(
        "- "
        f"{item.item_id}: type={item.item_type}; required={item.required}; "
        f"pages={item.traceability.source_pages}; "
        f"summary={_compact(item.summary, limit=PROMPT_REQUIRED_SUMMARY_LIMIT)!r}"
        for item in package.required_source_items
    )

    prompt = f"""Generate a normalized L4 draft for one approved candidate.
{previous}{findings}{existing}
Document:
- document_id: {package.document_id}
- source_file_name: {package.source_file_name}
- page_count: {package.page_count}
- candidate_id: {plan.candidate_id}
- generation_plan_id: {plan.plan_id}
- generation_mode: {generation_mode}
- title: {plan.proposed_title}
- primary_action: {plan.primary_action}
- primary_t_code_or_app: {primary}
- target_audience: {plan.target_audience}
- business_domain: {plan.business_domain}

Required output sections:
- introduction_purpose
- sub_process_general_concepts
- exceptions_and_troubleshooting
- appendix
- l4_normalized_text with only the candidate's main guide body

L4 body separation rules:
- l4_normalized_text may include the L4 title and operational procedure headings.
- l4_normalized_text must not include Purpose, Concepts, General Concepts, Roles and
  Responsibilities, Exceptions, Troubleshooting, Appendix, References, or Support Information
  sections.
- Keep the support-field prose out of l4_normalized_text even when it is useful context for
  writing clearer steps.
- In l4_procedure mode, l4_normalized_text must be executable procedure/action content.
- In reference_guide mode, l4_normalized_text must be practical reference-guide content for the
  candidate, such as rules, responsibilities, review points, decision criteria, and bounded action
  guidance. Do not invent transaction navigation, system screens, buttons, fields, or step
  sequences when they are not present.

Standalone guide style rules for all user-facing prose:
- Do not write phrases such as "the source states", "provided evidence", "source evidence",
  "supplied page excerpt", "the source does not include", or "the document shows".
- Convert evidence commentary into direct guide language.
- Enrich the procedure with explicit, operational details present in the context blocks, image
  descriptions, tables, and plan.
- If an option or detail is known to exist but is not specified, phrase it conditionally without
  inventing the missing detail.

Planned guide sections:
{section_lines or "- none"}

Planned procedure step groups:
{step_lines or "- none"}

Planned L4 operational images to place exactly once in l4_normalized_text:
{image_lines or "- none"}

Planned support/reference images. Use these only as evidence for support fields or traceability;
do not place their placeholders in l4_normalized_text:
{support_image_lines or "- none"}

Planned tables:
{table_lines or "- none"}

Required coverage items:
{required_items or "- none"}

Candidate context blocks:
Selected {len(context_blocks)} of {relevant_context_count} generation-relevant blocks.
Required and review-required blocks are retained; optional overflow is omitted from the
provider prompt only.
{context_lines or "- none"}

Source page excerpts:
{source_lines or "- none"}
"""
    return _enforce_prompt_budget(prompt)


def _context_line(block) -> str:
    return (
        "- "
        f"{block.context_block_id}: type={block.context_type.value}; "
        f"usage={block.intended_l4_usage.value}; requirement={block.requirement.value}; "
        f"pages={block.traceability.source_pages}; images={block.traceability.image_ids}; "
        f"tables={block.traceability.table_ids}; "
        f"summary={_compact(block.content_summary, limit=PROMPT_CONTEXT_SUMMARY_LIMIT)!r}; "
        f"excerpt={_compact(block.source_excerpt or '', limit=PROMPT_CONTEXT_EXCERPT_LIMIT)!r}"
    )


def _image_line(package: CandidateGenerationPackage, image) -> str:
    inventory = package.image_inventory.get(image.image_id)
    description = inventory.visual_description if inventory else None
    placeholder = image.image_placeholder or (inventory.placeholder if inventory else None)
    return (
        "- "
        f"{image.image_id}: placeholder={placeholder}; page={image.source_page}; "
        f"placement={image.placement_type.value}; target_section={image.target_section_id}; "
        f"target_step={image.target_step_group_id}; "
        f"purpose={_compact(image.instructional_purpose, limit=PROMPT_IMAGE_PURPOSE_LIMIT)!r}; "
        f"visual_description={_compact(description or '', limit=PROMPT_IMAGE_DESCRIPTION_LIMIT)!r}"
    )


def _step_line(step) -> str:
    return (
        "- "
        f"{step.step_group_id}: sequence={step.sequence}; "
        f"objective={_compact(step.objective, limit=PROMPT_STEP_TEXT_LIMIT)!r}; "
        f"intent={_compact(step.instruction_intent, limit=PROMPT_STEP_TEXT_LIMIT)!r}; "
        f"pages={step.source_traceability.source_pages}; "
        f"context_blocks={step.context_block_ids}; images={step.required_image_ids}; "
        f"tables={step.required_table_ids}; "
        f"decisions={_compact_list(step.decision_points)}; "
        f"expected={_compact(step.expected_result or '', limit=PROMPT_STEP_TEXT_LIMIT)!r}; "
        f"warnings={_compact_list(step.warnings)}; notes={_compact_list(step.notes)}"
    )


def _section_line(section) -> str:
    return (
        "- "
        f"{section.section_id}: sequence={section.sequence}; "
        f"type={section.section_type.value}; title={section.title!r}; "
        f"required={section.required}; missing_evidence={section.missing_evidence}; "
        f"context_blocks={section.context_block_ids}"
    )


def _selected_context_blocks(package: CandidateGenerationPackage) -> list:
    plan = package.generation_plan
    ordered_ids: list[str] = []
    _append_unique(
        ordered_ids,
        [
            item.item_id
            for item in package.required_source_items
            if item.item_id in package.context_blocks_by_id
        ],
    )
    for ids in _plan_context_id_lists(plan):
        _append_unique(ordered_ids, ids)
    for section in sorted(plan.section_sequence, key=lambda item: item.sequence):
        _append_unique(ordered_ids, section.context_block_ids)
    for step in sorted(plan.procedure_outline, key=lambda item: item.sequence):
        _append_unique(ordered_ids, step.context_block_ids)
    for block in sorted(package.context_blocks, key=_context_sort_key):
        if _is_generation_relevant_context(block):
            _append_unique(ordered_ids, [block.context_block_id])

    selected = []
    selected_ids: set[str] = set()
    for block_id in ordered_ids:
        block = package.context_blocks_by_id.get(block_id)
        if block is None or block.context_block_id in selected_ids:
            continue
        if len(selected) >= PROMPT_CONTEXT_BLOCK_LIMIT and not _is_required_context(block):
            continue
        selected.append(block)
        selected_ids.add(block.context_block_id)
    return selected


def _selected_source_pages(package: CandidateGenerationPackage, context_blocks: list) -> list:
    page_numbers: list[int] = []
    _append_unique_ints(page_numbers, package.generation_plan.source_traceability.source_pages)
    for block in context_blocks:
        _append_unique_ints(page_numbers, block.traceability.source_pages)
    for image in package.planned_images:
        _append_unique_ints(page_numbers, [image.source_page])
    for table in package.planned_tables:
        _append_unique_ints(page_numbers, [table.source_page])

    pages_by_number = {page.page_number: page for page in package.source_pages}
    selected = [pages_by_number[number] for number in page_numbers if number in pages_by_number]
    selected_ids = {page.page_number for page in selected}
    for page in package.source_pages:
        if len(selected) >= PROMPT_SOURCE_PAGE_LIMIT:
            break
        if page.page_number not in selected_ids:
            selected.append(page)
            selected_ids.add(page.page_number)
    return selected[:PROMPT_SOURCE_PAGE_LIMIT]


def _plan_context_id_lists(plan) -> list[list[str]]:
    return [
        plan.purpose_context_block_ids,
        plan.prerequisite_context_block_ids,
        plan.dependency_context_block_ids,
        plan.role_context_block_ids,
        plan.validation_context_block_ids,
        plan.troubleshooting_context_block_ids,
        plan.warning_context_block_ids,
        plan.exception_context_block_ids,
        plan.example_context_block_ids,
        plan.appendix_context_block_ids,
    ]


def _context_sort_key(block) -> tuple[int, int, str]:
    page_number = block.traceability.source_pages[0] if block.traceability.source_pages else 999_999
    ordering_hint = block.ordering_hint if block.ordering_hint is not None else 999_999
    return (page_number, ordering_hint, block.context_block_id)


def _is_generation_relevant_context(block) -> bool:
    return (
        block.requirement.value != "excluded"
        and block.intended_l4_usage.value != "exclude_from_l4"
    )


def _is_required_context(block) -> bool:
    return block.requirement.value in {"required", "review_required"}


def _generation_relevant_context_count(package: CandidateGenerationPackage) -> int:
    return sum(1 for block in package.context_blocks if _is_generation_relevant_context(block))


def _append_unique(target: list[str], values: list[str]) -> None:
    seen = set(target)
    for value in values:
        if value not in seen:
            target.append(value)
            seen.add(value)


def _append_unique_ints(target: list[int], values: list[int]) -> None:
    seen = set(target)
    for value in values:
        if value not in seen:
            target.append(value)
            seen.add(value)


def _compact_list(values: list[str], *, item_limit: int = 120, list_limit: int = 6) -> str:
    compacted = [_compact(str(value), limit=item_limit) for value in values[:list_limit]]
    if len(values) > list_limit:
        compacted.append(f"... {len(values) - list_limit} more")
    return json.dumps(compacted, ensure_ascii=False)


def _enforce_prompt_budget(prompt: str) -> str:
    if len(prompt) <= PROMPT_MAX_CHARS:
        return prompt
    notice = (
        "\n\n[Provider prompt truncated to stay within the normalized L4 request budget. "
        "Use only the evidence shown above.]\n"
    )
    return prompt[: PROMPT_MAX_CHARS - len(notice)].rstrip() + notice


def _compact(value: str, *, limit: int) -> str:
    compacted = re.sub(r"\s+", " ", value).strip()
    if len(compacted) <= limit:
        return compacted
    return compacted[: limit - 3].rstrip() + "..."
