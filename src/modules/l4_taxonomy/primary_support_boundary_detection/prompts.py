"""Prompt text for structured primary/support boundary detection."""

from __future__ import annotations

from ..contracts.l4_candidate_detection import L4CandidateDetectionResult
from .inventory import DocumentInventory

SYSTEM_PROMPT = """You resolve primary/supporting process roles and exact L4 source boundaries.

Return only the requested structured output that validates against the
PrimarySupportBoundaryResult contract. Do not generate final L4 content.

Rules:
- One finalized L4 boundary must represent exactly one operational action.
- Do not promote support, investigation, validation, navigation, or rejected references to primary.
- A page can be transition, shared, support-only, noise, unrelated, or unresolved.
- Preserve source evidence, screenshots, image placeholders, and table references.
- Do not force every page into an exclusive candidate boundary.
- If evidence is missing or ambiguous, mark the candidate or page review-required/unresolved.
- Training/reference and weak workshop sources must not gain fabricated executable boundaries.
"""


def build_human_prompt(
    *,
    inventory: DocumentInventory,
    candidates: L4CandidateDetectionResult,
    previous_error: str | None = None,
) -> str:
    """Build compact structured prompt context for the boundary resolver."""

    previous_error_text = (
        "\nPrevious invalid output or validation error:\n"
        f"{previous_error}\n"
        "Repair the result while preserving candidate IDs and source evidence.\n"
        if previous_error
        else ""
    )
    candidate_lines = "\n".join(
        _candidate_summary(candidate)
        for candidate in [
            *candidates.detected_candidates,
            *candidates.rejected_candidates,
            *candidates.non_l4_mentions,
        ]
    )
    page_lines = "\n".join(
        "- page "
        f"{page.page_number}: heading={page.heading!r}; refs={page.system_references}; "
        f"candidate_ids={page.candidate_ids}; evidence_ids={page.candidate_evidence_ids}; "
        f"images={page.image_ids}; verbs={page.procedural_verb_count}; "
        f"starts={page.process_start_indicator_count}; ends={page.process_end_indicator_count}; "
        f"transitions={page.transition_phrase_count}"
        for page in inventory.pages
    )
    return f"""Resolve primary/supporting roles and final boundaries.
{previous_error_text}
Document:
- document_id: {inventory.document_id}
- source_file_name: {inventory.source_file_name}
- page_count: {inventory.page_count}
- input_fingerprint: {inventory.input_fingerprint}

Upstream candidate summaries:
{candidate_lines or "- none"}

Global supporting references:
{[reference.model_dump(mode="json") for reference in candidates.global_supporting_processes]}

Page inventory:
{page_lines or "- no pages"}
"""


def _candidate_summary(candidate) -> str:
    primary = (
        candidate.primary_t_code_or_app.name
        if candidate.primary_t_code_or_app is not None
        else None
    )
    hints = [hint.model_dump(mode="json") for hint in candidate.downstream_boundary_hints]
    return (
        f"- {candidate.candidate_id}: title={candidate.candidate_title!r}; "
        f"type={candidate.candidate_type}; primary={primary}; "
        f"should_generate_l4={candidate.should_generate_l4}; pages={candidate.source_pages}; "
        f"hints={hints}; flags={[flag.code for flag in candidate.review_flags]}"
    )
