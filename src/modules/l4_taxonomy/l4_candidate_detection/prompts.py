"""Prompt text for structured L4 candidate detection."""

from __future__ import annotations

from .signals import CandidateDetectionSignals

SYSTEM_PROMPT = """You identify possible L4 job-aid candidates in one processed enterprise source.

Return only the requested structured output that validates against the L4 candidate detection
contract. Do not generate an L4 job aid. Do not perform final boundary detection.

Important rules:
- One L4 candidate must represent one operational process or action.
- Do not create one candidate for every SAP T-code mention.
- Treat supporting, reporting, validation, navigation, and investigation transactions as
  supporting or rejected unless they have standalone procedural evidence.
- Training/reference sources may contain useful knowledge without being generatable.
- Workshop, conceptual, image-heavy, or weak procedural sources must not be forced into L4s.
- should_generate_l4=true requires strong executable steps, traceable evidence, and clear source
  pages.
- downstream_boundary_hints are approximate hints only, not final included/excluded boundaries.
- Preserve document role classification and source provenance from the provided inputs.
"""


def build_human_prompt(
    *,
    document_text: str,
    signals: CandidateDetectionSignals,
    classification_summary: str,
    previous_error: str | None = None,
) -> str:
    """Build a compact prompt containing deterministic signals and source excerpts."""

    previous_error_text = (
        "\nPrevious malformed or invalid output error:\n"
        f"{previous_error}\n"
        "Correct the structure and business decision while preserving evidence.\n"
        if previous_error
        else ""
    )
    reference_pages = ", ".join(
        f"{reference}: {pages}"
        for reference, pages in list(signals.system_reference_pages.items())[:40]
    )
    page_signal_lines = "\n".join(
        f"- page {page.page_number}: refs={page.system_references}, "
        f"verbs={page.procedural_verb_count}, steps={page.numbered_step_count}, "
        f"bullets={page.bullet_count}, screenshots={page.screenshot_count}, "
        f"tables={page.table_count}"
        for page in signals.pages[:60]
    )

    return f"""Detect L4 candidates using the classification result, deterministic signals, and
source excerpt.
{previous_error_text}
Classification summary:
{classification_summary}

Document metadata:
- document_id: {signals.document_id}
- source_file_name: {signals.source_file_name}
- source_file_type: {signals.source_file_type}
- document_role: {signals.document_role}
- estimated_l4_cardinality: {signals.estimated_l4_cardinality}
- page_count: {signals.page_count}
- input_fingerprint: {signals.input_fingerprint}

Deterministic signals:
- unique_system_references: {signals.unique_system_references}
- system_reference_pages: {reference_pages or "none"}
- procedural_page_count: {signals.procedural_page_count}
- screenshot_page_count: {signals.screenshot_page_count}
- table_page_count: {signals.table_page_count}
- missing_page_markers: {signals.missing_page_markers}

Page signals:
{page_signal_lines or "- No page signals available."}

Source excerpt:
{document_text[:12000]}
"""
