"""Prompt text for structured support-context classification and L4 planning."""

from __future__ import annotations

from .inventory import PlanningDocumentInventory

SYSTEM_PROMPT = """You classify support context and create traceable L4 generation plans.

Return only structured output that validates against the SupportContextAndL4PlanResult contract.
Do not generate final normalized L4 prose.

Rules:
- Use only upstream-confirmed or review-required candidates for generation plans.
- Rejected upstream candidates may have classified context but must not receive ready plans.
- Preserve source pages, evidence IDs, image IDs, image placeholders, and table IDs.
- Decide how each context block should be used by downstream generation.
- Include shared or transition content only where relevant to a candidate.
- Do not copy shared pages blindly into every L4.
- Training/reference and weak workshop sources must preserve missing operational steps.
- If evidence is missing or ambiguous, mark requires_review or insufficient_source.
- Exclude repeated branding, copyright, and extraction artifacts.
"""


def build_human_prompt(
    *,
    inventory: PlanningDocumentInventory,
    previous_error: str | None = None,
) -> str:
    """Build compact structured prompt context for the planning resolver."""

    previous_error_text = (
        "\nPrevious invalid output or validation error:\n"
        f"{previous_error}\n"
        "Repair only invalid fields while preserving candidate IDs and source evidence.\n"
        if previous_error
        else ""
    )
    candidate_lines = "\n".join(_candidate_summary(candidate) for candidate in inventory.candidates)
    block_lines = "\n".join(
        "- "
        f"{block.block_id}: page={block.page_number}; type={block.block_type}; "
        f"owners={block.owner_candidate_ids}; ranges={block.boundary_range_ids}; "
        f"range_types={[item.value for item in block.boundary_range_types]}; "
        f"images={block.image_ids}; tables={block.table_ids}; "
        f"refs={block.system_references}; text={block.text_preview!r}"
        for block in inventory.blocks
    )
    return f"""Classify support context and plan downstream L4 generation.
{previous_error_text}
Document:
- document_id: {inventory.document_id}
- source_file_name: {inventory.source_file_name}
- page_count: {inventory.page_count}
- input_fingerprint: {inventory.input_fingerprint}

Candidate inventories:
{candidate_lines or "- none"}

Content blocks:
{block_lines or "- no blocks"}
"""


def _candidate_summary(candidate) -> str:
    primary = (
        candidate.primary_t_code_or_app.name
        if candidate.primary_t_code_or_app is not None
        else None
    )
    return (
        f"- {candidate.candidate_id}: title={candidate.candidate_title!r}; "
        f"status={candidate.candidate_status.value}; "
        f"should_generate_l4={candidate.should_generate_l4}; "
        f"plan_eligible={candidate.plan_eligible}; primary={primary}; "
        f"core={candidate.core_pages}; support={candidate.support_pages}; "
        f"shared={candidate.shared_pages}; transition={candidate.transition_pages}; "
        f"unresolved={candidate.unresolved_pages}; flags={candidate.review_flag_codes}"
    )
