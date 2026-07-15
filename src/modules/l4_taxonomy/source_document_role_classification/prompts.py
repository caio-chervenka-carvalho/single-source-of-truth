"""Prompt text for source document role classification."""

from .models import DeterministicDocumentSignals

SYSTEM_PROMPT = """You classify the role of one complete processed enterprise source document.

Return only the requested structured output. Do not identify, list, or generate L4 candidates.

Allowed document roles:
- single_l4: one clear procedural source suitable for one downstream L4 job aid.
- multi_l4: one source containing multiple distinct procedural scopes.
- training_reference: training or reference material that may contain useful L4 context.
- workshop_weak_source: workshop, conceptual, image-heavy, or weak procedural material.
- unknown: insufficient or conflicting evidence.

Important rules:
- Do not equate many system or T-code mentions with multi_l4 unless scopes are distinct.
- Do not equate a long, detailed procedure for one app/report with multi_l4.
- Do not classify training material as unusable only because it is training.
- Do not treat image-heavy material as procedural unless images support executable steps.
- Do not infer a single L4 from title alone.
- If strong deterministic signals contradict your initial role, correct the role.
- Prefer requires_human_review when evidence is conflicting, missing, or weak.
"""


def build_human_prompt(
    *,
    document_text: str,
    signals: DeterministicDocumentSignals,
    evidence_snippets: list[str],
    previous_error: str | None = None,
) -> str:
    """Build a compact prompt with structured signals and short source snippets."""

    previous_error_text = (
        "\nPrevious malformed or invalid output error:\n"
        f"{previous_error}\n"
        "Correct the structure and business decision.\n"
        if previous_error
        else ""
    )

    snippets = "\n".join(f"- {snippet}" for snippet in evidence_snippets[:18])
    unique_refs = ", ".join(signals.unique_system_references[:30]) or "none"
    document_excerpt = document_text[:7000]

    return f"""Classify the complete source document role using these signals and snippets.
{previous_error_text}
Document metadata:
- document_id: {signals.document_id}
- source_file_name: {signals.source_file_name}
- source_file_type: {signals.source_file_type}
- page_count: {signals.page_count}

Deterministic signals:
- page_marker_count: {signals.page_marker_count}
- text_length: {signals.text_length}
- image_block_count: {signals.image_block_count}
- payload_image_count: {signals.payload_image_count}
- screenshot_image_count: {signals.screenshot_image_count}
- numbered_step_count: {signals.numbered_step_count}
- bullet_count: {signals.bullet_count}
- procedural_verb_count: {signals.procedural_verb_count}
- job_aid_indicator_count: {signals.job_aid_indicator_count}
- training_indicator_count: {signals.training_indicator_count}
- workshop_indicator_count: {signals.workshop_indicator_count}
- conceptual_indicator_count: {signals.conceptual_indicator_count}
- action_phrase_count: {signals.action_phrase_count}
- repeated_procedure_heading_count: {signals.repeated_procedure_heading_count}
- system_reference_mention_count: {signals.system_reference_mention_count}
- unique_system_references: {unique_refs}
- missing_page_markers: {signals.missing_page_markers}
- malformed_payload: {signals.malformed_payload}
- unsupported_file_type: {signals.unsupported_file_type}

Deterministic guardrails:
- Strong single_l4 signals: one dominant app/report, repeated mentions of the same system,
  numbered steps or screenshots, and no distinct procedure-boundary evidence. Do not inflate this
  into multi_l4.
- Strong multi_l4 signals: many system references plus repeated procedure scopes, high procedural
  density, and screenshots. Do not collapse this into single_l4.
- Strong workshop_weak_source signals: PowerPoint, no numbered steps, no screenshots, weak
  procedure, and high workshop/conceptual density. Do not label this as training_reference.

Traceable evidence snippets:
{snippets or "- No snippets available."}

Document excerpt:
{document_excerpt}
"""
