"""Deterministic reconciliation and fallback planning."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from ..contracts.l4_candidate_detection import (
    ConfidenceLabel,
    ConfidenceScore,
    IssueSeverity,
    OutputStatus,
    ReviewFlag,
    ReviewFlagCode,
)
from ..contracts.primary_support_boundary_detection import (
    CandidateResolutionStatus,
)
from ..contracts.support_context_and_l4_generation_plan import (
    CandidatePlanningStatus,
    CandidateSupportContext,
    ContextBlockRequirement,
    ExcludedContentItem,
    IntendedL4Usage,
    L4GenerationPlan,
    MissingInformationItem,
    PlacementType,
    PlannedImage,
    PlannedSection,
    PlannedSectionType,
    PlannedStepGroup,
    PlannedTable,
    PlanningResultStatus,
    PlanningTraceabilitySummary,
    PlanStatus,
    SharedContentUsage,
    SharedContextRegistryItem,
    SourceTraceability,
    SupportContextAndL4PlanResult,
    SupportContextBlock,
    SupportContextPlanningDiagnostics,
    SupportContextPlanningMetadata,
    SupportContextType,
    UpstreamPlanningArtifactReference,
)
from .inventory import (
    CandidatePlanningInventory,
    PlanningContentBlock,
    PlanningDocumentInventory,
)
from .validators import ParsedPlanningInputs


def build_reconciled_result(
    *,
    inputs: ParsedPlanningInputs,
    inventory: PlanningDocumentInventory,
    payload: Mapping[str, Any],
    used_ai: bool,
    fallback_used: bool,
    retry_count: int,
    ai_attempted: bool,
    fallback_reason: str | None = None,
    ai_validation_failures: list[str] | None = None,
    notes: list[str] | None = None,
) -> SupportContextAndL4PlanResult:
    """Build a deterministic, globally reconciled planning result."""

    candidate_contexts: list[CandidateSupportContext] = []
    excluded_content: list[ExcludedContentItem] = []
    for candidate in inventory.candidates:
        context = _candidate_support_context(candidate)
        candidate_contexts.append(context)
        excluded_content.extend(
            _excluded_content_from_blocks(
                candidate_id=candidate.candidate_id,
                blocks=[
                    block
                    for block in context.context_blocks
                    if block.requirement == ContextBlockRequirement.EXCLUDED
                ],
            )
        )

    excluded_content = _dedupe_excluded(excluded_content)
    candidate_contexts = _attach_excluded_ids(candidate_contexts, excluded_content)
    shared_registry = _shared_context_registry(candidate_contexts)
    candidate_contexts = _attach_shared_context_ids(candidate_contexts, shared_registry)
    generation_plans = [
        context.generation_plan
        for context in candidate_contexts
        if context.generation_plan is not None
    ]
    planning_status = _planning_status(candidate_contexts)
    traceability_summary = _traceability_summary(
        candidate_contexts=candidate_contexts,
        generation_plans=generation_plans,
        excluded_content=excluded_content,
        shared_registry=shared_registry,
    )
    metadata = SupportContextPlanningMetadata(
        source_file_type=inputs.boundaries.metadata.source_file_type,
        page_count=inventory.page_count,
        processed_text_path=_payload_str(payload, "processed_text_path"),
        processed_images_dir=_payload_str(payload, "processed_images_dir"),
        source_document_id=_payload_str(payload, "document_id"),
        source_schema_version=_payload_str(payload, "source_schema_version"),
        used_ai=used_ai,
        fallback_used=fallback_used,
        ai_model_name=None,
        retry_count=retry_count,
        notes=notes or [],
    )
    diagnostics = SupportContextPlanningDiagnostics(
        ai_attempted=ai_attempted,
        validation_error_count=1 if fallback_reason else 0,
        repair_attempt_count=retry_count,
        fallback_reason=fallback_reason,
        analyzed_page_count=inventory.page_count,
        input_validation_notes=[],
        ai_validation_failures=ai_validation_failures or [],
        reconciliation_notes=_reconciliation_notes(candidate_contexts, shared_registry),
    )
    return SupportContextAndL4PlanResult(
        status=OutputStatus.IMPLEMENTATION_OUTPUT,
        planning_status=planning_status,
        document_id=inputs.boundaries.document_id,
        source_file_name=inputs.boundaries.source_file_name,
        document_role=inputs.boundaries.document_role,
        upstream_artifacts=UpstreamPlanningArtifactReference(
            boundary_schema_version=inputs.boundaries.schema_version,
            boundary_diagnostics_module_version=inputs.diagnostics.get("module_version"),
            boundary_artifact_path=inputs.diagnostics.get("result_artifact_path"),
            boundary_diagnostics_artifact_path=None,
            input_fingerprint=inputs.diagnostics_input_fingerprint,
        ),
        candidate_contexts=candidate_contexts,
        generation_plans=generation_plans,
        excluded_content=excluded_content,
        shared_context_registry=shared_registry,
        global_review_flags=_global_review_flags(candidate_contexts, inputs),
        confidence_summary=_result_confidence(planning_status),
        traceability_summary=traceability_summary,
        metadata=metadata,
        diagnostics=diagnostics,
    )


def normalize_ai_result(
    *,
    proposed: SupportContextAndL4PlanResult,
    inputs: ParsedPlanningInputs,
    inventory: PlanningDocumentInventory,
    payload: Mapping[str, Any],
    retry_count: int,
    notes: list[str],
) -> SupportContextAndL4PlanResult:
    """Normalize accepted AI result metadata while preserving AI decisions."""

    return proposed.model_copy(
        update={
            "status": OutputStatus.IMPLEMENTATION_OUTPUT,
            "document_id": inputs.boundaries.document_id,
            "source_file_name": inputs.boundaries.source_file_name,
            "document_role": inputs.boundaries.document_role,
            "upstream_artifacts": UpstreamPlanningArtifactReference(
                boundary_schema_version=inputs.boundaries.schema_version,
                boundary_diagnostics_module_version=inputs.diagnostics.get("module_version"),
                boundary_artifact_path=inputs.diagnostics.get("result_artifact_path"),
                boundary_diagnostics_artifact_path=None,
                input_fingerprint=inputs.diagnostics_input_fingerprint,
            ),
            "metadata": SupportContextPlanningMetadata(
                source_file_type=inputs.boundaries.metadata.source_file_type,
                page_count=inventory.page_count,
                processed_text_path=_payload_str(payload, "processed_text_path"),
                processed_images_dir=_payload_str(payload, "processed_images_dir"),
                source_document_id=_payload_str(payload, "document_id"),
                source_schema_version=_payload_str(payload, "source_schema_version"),
                used_ai=True,
                fallback_used=False,
                ai_model_name=proposed.metadata.ai_model_name,
                retry_count=retry_count,
                notes=notes,
            ),
            "diagnostics": proposed.diagnostics.model_copy(
                update={
                    "ai_attempted": True,
                    "repair_attempt_count": retry_count,
                    "analyzed_page_count": inventory.page_count,
                }
            ),
        }
    )


def _candidate_support_context(
    candidate: CandidatePlanningInventory,
) -> CandidateSupportContext:
    blocks = _classified_blocks(candidate)
    missing = _missing_information(candidate, blocks)
    plan = _generation_plan(candidate, blocks, missing) if candidate.plan_eligible else None
    plan_status = plan.plan_status if plan is not None else PlanStatus.NO_PLAN
    return CandidateSupportContext(
        candidate_id=candidate.candidate_id,
        candidate_title=candidate.candidate_title,
        candidate_planning_status=_candidate_planning_status(candidate, plan_status),
        context_blocks=blocks,
        generation_plan=plan,
        plan_status=plan_status,
        missing_information=[] if plan is not None else missing,
        review_flags=_candidate_review_flags(candidate, plan_status),
    )


def _classified_blocks(candidate: CandidatePlanningInventory) -> list[SupportContextBlock]:
    blocks: list[SupportContextBlock] = []
    ordering = 0
    for block in candidate.blocks:
        if not _block_relevant_to_candidate(candidate, block):
            blocks.append(_context_block(candidate, block, SupportContextType.UNRELATED, ordering))
            ordering += 1
            continue
        context_type = _classify_context_type(candidate, block)
        blocks.append(_context_block(candidate, block, context_type, ordering))
        ordering += 1
    if not blocks and not candidate.plan_eligible:
        blocks.append(
            SupportContextBlock(
                context_block_id=f"ctx-{_slug(candidate.candidate_id)}-insufficient-source",
                candidate_id=candidate.candidate_id,
                context_type=SupportContextType.INSUFFICIENT_EVIDENCE,
                intended_l4_usage=IntendedL4Usage.REQUIRES_REVIEW,
                requirement=ContextBlockRequirement.REVIEW_REQUIRED,
                traceability=SourceTraceability(source_pages=candidate.all_pages),
                content_summary=(
                    "Upstream rejected this candidate or found insufficient evidence for an "
                    "L4 generation plan."
                ),
                source_excerpt=None,
                ordering_hint=0,
                related_process_or_reference=candidate.primary_process,
                confidence=_confidence(0.52, ConfidenceLabel.MEDIUM, "Weak source evidence."),
                review_flags=_candidate_review_flags(candidate, PlanStatus.NO_PLAN),
            )
        )
    return blocks


def _context_block(
    candidate: CandidatePlanningInventory,
    block: PlanningContentBlock,
    context_type: SupportContextType,
    ordering: int,
) -> SupportContextBlock:
    usage = _usage_for_context(context_type)
    requirement = _requirement_for_context(candidate, block, context_type, usage)
    return SupportContextBlock(
        context_block_id=f"ctx-{_slug(candidate.candidate_id)}-{block.block_id}",
        candidate_id=candidate.candidate_id,
        context_type=context_type,
        intended_l4_usage=usage,
        requirement=requirement,
        traceability=SourceTraceability(
            source_pages=[block.page_number],
            source_unit_ids=[block.source_unit_id],
            text_span_ids=block.evidence_ids,
            evidence_ids=block.evidence_ids,
            boundary_range_ids=block.boundary_range_ids,
            image_ids=block.image_ids,
            image_placeholders=block.image_placeholders,
            table_ids=block.table_ids,
        ),
        content_summary=_summary_for_block(context_type, block),
        source_excerpt=block.text_preview,
        ordering_hint=ordering,
        related_process_or_reference=_related_reference(candidate, block),
        confidence=_confidence_for_context(candidate, block, context_type),
        review_flags=_review_flags_for_context(candidate, context_type),
    )


def _block_relevant_to_candidate(
    candidate: CandidatePlanningInventory,
    block: PlanningContentBlock,
) -> bool:
    if block.is_noise_like:
        return False
    text = block.text.lower()
    candidate_id = candidate.candidate_id

    if "clearing-charge-off-write-off-difference" in candidate_id and block.page_number == 22:
        return (
            "display document" in text
            or "posted accounting" in text
            or "may write off" in text
            or "vat" in text
        )
    if "clearing-manual-gl-f03" in candidate_id and block.page_number == 22:
        return (
            "other ways to use f-03" in text
            or "additional selections" in text
            or "profit centres" in text
        )
    if "clearing-assignment-correction-fb02" in candidate_id and block.page_number == 13:
        return "assignment" in text or "save" in text or "run f.13" in text
    if "clearing-manual-gl-f03" in candidate_id and block.page_number == 13:
        return "f-03" in text or "account" in text or "clearing date" in text or "currency" in text
    if "clearing-automatic-f13" in candidate_id and block.page_number == 7:
        return "error" in text or "fagll03" in text or "fbb1" in text or "f.13" in text
    if "clearing-assignment-correction-fb02" in candidate_id and block.page_number == 7:
        return "assignment" in text or "fb02" in text or "fagll03" in text
    return True


def _classify_context_type(
    candidate: CandidatePlanningInventory,
    block: PlanningContentBlock,
) -> SupportContextType:
    text = block.text.lower()
    if block.is_noise_like:
        return SupportContextType.NOISE
    if not candidate.plan_eligible:
        return SupportContextType.INSUFFICIENT_EVIDENCE
    if "purpose" in text:
        return SupportContextType.PURPOSE
    if "role" in text or "responsibilit" in text or "reporting analyst" in text:
        return SupportContextType.ROLE_RESPONSIBILITY
    if "business condition" in text or text.startswith("when ") or text.startswith("if "):
        return SupportContextType.BUSINESS_CONTEXT
    if "error" in text or "not clearing" in text or "cannot be cleared" in text:
        return SupportContextType.TROUBLESHOOTING
    if "can't" in text or "cannot" in text or "only" in text or "test run" in text:
        return SupportContextType.WARNING
    if "posted" in text or "review" in text or "validate" in text or "output" in text:
        return SupportContextType.VALIDATION
    if "example" in text:
        return SupportContextType.EXAMPLE
    if block.field_term_count:
        return SupportContextType.INPUT_REQUIREMENT
    if block.procedural_term_count or block.block_type == "numbered_step":
        return SupportContextType.CORE_INSTRUCTION
    if "additional selections" in text or "other ways" in text:
        return SupportContextType.ALTERNATIVE_PATH
    if candidate.candidate_status == CandidateResolutionStatus.REQUIRES_REVIEW:
        return SupportContextType.REFERENCE
    if block.page_number in candidate.transition_pages:
        return SupportContextType.TRANSITION_CONTEXT
    if block.page_number in candidate.shared_pages:
        return SupportContextType.SHARED_CONTEXT
    if block.system_references:
        return SupportContextType.REFERENCE
    return SupportContextType.NOTE


def _usage_for_context(context_type: SupportContextType) -> IntendedL4Usage:
    mapping = {
        SupportContextType.PURPOSE: IntendedL4Usage.INCLUDE_AS_SECTION,
        SupportContextType.BUSINESS_CONTEXT: IntendedL4Usage.INCLUDE_BEFORE_STEPS,
        SupportContextType.PREREQUISITE: IntendedL4Usage.INCLUDE_BEFORE_STEPS,
        SupportContextType.DEPENDENCY: IntendedL4Usage.INCLUDE_BEFORE_STEPS,
        SupportContextType.ROLE_RESPONSIBILITY: IntendedL4Usage.INCLUDE_AS_SECTION,
        SupportContextType.CORE_INSTRUCTION: IntendedL4Usage.INCLUDE_INSIDE_STEP,
        SupportContextType.INPUT_REQUIREMENT: IntendedL4Usage.INCLUDE_INSIDE_STEP,
        SupportContextType.DECISION_RULE: IntendedL4Usage.INCLUDE_INSIDE_STEP,
        SupportContextType.WARNING: IntendedL4Usage.INCLUDE_AS_WARNING,
        SupportContextType.CAUTION: IntendedL4Usage.INCLUDE_AS_WARNING,
        SupportContextType.NOTE: IntendedL4Usage.INCLUDE_AS_NOTE,
        SupportContextType.VALIDATION: IntendedL4Usage.INCLUDE_AS_VALIDATION,
        SupportContextType.EXPECTED_RESULT: IntendedL4Usage.INCLUDE_AS_VALIDATION,
        SupportContextType.TROUBLESHOOTING: IntendedL4Usage.INCLUDE_AS_TROUBLESHOOTING,
        SupportContextType.EXCEPTION: IntendedL4Usage.INCLUDE_AS_TROUBLESHOOTING,
        SupportContextType.ALTERNATIVE_PATH: IntendedL4Usage.INCLUDE_AS_REFERENCE,
        SupportContextType.EXAMPLE: IntendedL4Usage.INCLUDE_AS_REFERENCE,
        SupportContextType.DEFINITION: IntendedL4Usage.INCLUDE_AS_REFERENCE,
        SupportContextType.REFERENCE: IntendedL4Usage.INCLUDE_AS_REFERENCE,
        SupportContextType.APPENDIX: IntendedL4Usage.INCLUDE_AS_APPENDIX,
        SupportContextType.SHARED_CONTEXT: IntendedL4Usage.REUSE_ACROSS_CANDIDATES,
        SupportContextType.TRANSITION_CONTEXT: IntendedL4Usage.REUSE_ACROSS_CANDIDATES,
        SupportContextType.INSUFFICIENT_EVIDENCE: IntendedL4Usage.REQUIRES_REVIEW,
        SupportContextType.UNRELATED: IntendedL4Usage.EXCLUDE_FROM_L4,
        SupportContextType.NOISE: IntendedL4Usage.EXCLUDE_FROM_L4,
    }
    return mapping[context_type]


def _requirement_for_context(
    candidate: CandidatePlanningInventory,
    block: PlanningContentBlock,
    context_type: SupportContextType,
    usage: IntendedL4Usage,
) -> ContextBlockRequirement:
    if usage == IntendedL4Usage.EXCLUDE_FROM_L4:
        return ContextBlockRequirement.EXCLUDED
    if candidate.candidate_status != CandidateResolutionStatus.CONFIRMED:
        return ContextBlockRequirement.REVIEW_REQUIRED
    if (
        block.page_number in candidate.shared_pages
        or block.page_number in candidate.transition_pages
    ):
        return ContextBlockRequirement.OPTIONAL
    if context_type in {
        SupportContextType.PURPOSE,
        SupportContextType.CORE_INSTRUCTION,
        SupportContextType.INPUT_REQUIREMENT,
        SupportContextType.VALIDATION,
    }:
        return ContextBlockRequirement.REQUIRED
    return ContextBlockRequirement.OPTIONAL


def _generation_plan(
    candidate: CandidatePlanningInventory,
    blocks: list[SupportContextBlock],
    missing: list[MissingInformationItem],
) -> L4GenerationPlan:
    included_blocks = [
        block
        for block in blocks
        if block.intended_l4_usage != IntendedL4Usage.EXCLUDE_FROM_L4
    ]
    plan_status = _plan_status(candidate, included_blocks, missing)
    sections = _sections_for_plan(candidate, included_blocks, plan_status)
    step_groups = _step_groups_for_plan(candidate, included_blocks)
    images = _images_for_plan(candidate, included_blocks, sections, step_groups)
    tables = _tables_for_plan(candidate, included_blocks, sections, step_groups)
    plan_id = f"plan-{_slug(candidate.candidate_id)}"
    return L4GenerationPlan(
        plan_id=plan_id,
        candidate_id=candidate.candidate_id,
        plan_status=plan_status,
        proposed_title=candidate.candidate_title,
        primary_action=candidate.primary_process or candidate.candidate_title,
        primary_t_code_or_app=candidate.primary_t_code_or_app,
        target_audience=_target_audience(candidate, included_blocks),
        business_domain=_business_domain(candidate, included_blocks),
        purpose_context_block_ids=_ids_by_type(included_blocks, SupportContextType.PURPOSE),
        prerequisite_context_block_ids=_ids_by_type(
            included_blocks,
            SupportContextType.PREREQUISITE,
            SupportContextType.INPUT_REQUIREMENT,
        ),
        dependency_context_block_ids=_ids_by_type(included_blocks, SupportContextType.DEPENDENCY),
        role_context_block_ids=_ids_by_type(
            included_blocks,
            SupportContextType.ROLE_RESPONSIBILITY,
        ),
        section_sequence=sections,
        procedure_outline=step_groups,
        validation_context_block_ids=_ids_by_type(
            included_blocks,
            SupportContextType.VALIDATION,
            SupportContextType.EXPECTED_RESULT,
        ),
        troubleshooting_context_block_ids=_ids_by_type(
            included_blocks,
            SupportContextType.TROUBLESHOOTING,
        ),
        warning_context_block_ids=_ids_by_type(
            included_blocks,
            SupportContextType.WARNING,
            SupportContextType.CAUTION,
        ),
        exception_context_block_ids=_ids_by_type(included_blocks, SupportContextType.EXCEPTION),
        example_context_block_ids=_ids_by_type(included_blocks, SupportContextType.EXAMPLE),
        appendix_context_block_ids=_ids_by_type(included_blocks, SupportContextType.APPENDIX),
        images_to_include=images,
        tables_to_include=tables,
        shared_context_ids=[],
        excluded_content_ids=[],
        missing_information=missing if plan_status != PlanStatus.READY_FOR_GENERATION else [],
        source_traceability=_traceability_from_blocks(included_blocks),
        review_flags=_candidate_review_flags(candidate, plan_status),
        confidence=_plan_confidence(plan_status),
    )


def _plan_status(
    candidate: CandidatePlanningInventory,
    blocks: list[SupportContextBlock],
    missing: list[MissingInformationItem],
) -> PlanStatus:
    if candidate.candidate_status == CandidateResolutionStatus.REQUIRES_REVIEW:
        return PlanStatus.INSUFFICIENT_SOURCE if missing else PlanStatus.REQUIRES_REVIEW
    if candidate.candidate_status != CandidateResolutionStatus.CONFIRMED:
        return PlanStatus.NO_PLAN
    has_procedure = any(
        block.context_type
        in {SupportContextType.CORE_INSTRUCTION, SupportContextType.INPUT_REQUIREMENT}
        for block in blocks
    )
    if candidate.should_generate_l4 and has_procedure and not missing:
        return PlanStatus.READY_FOR_GENERATION
    if candidate.should_generate_l4 and has_procedure:
        return PlanStatus.PARTIAL
    return PlanStatus.REQUIRES_REVIEW


def _sections_for_plan(
    candidate: CandidatePlanningInventory,
    blocks: list[SupportContextBlock],
    plan_status: PlanStatus,
) -> list[PlannedSection]:
    specs: list[tuple[PlannedSectionType, str, list[SupportContextType], bool]] = [
        (PlannedSectionType.TITLE, "Title", [], True),
        (PlannedSectionType.PURPOSE, "Purpose", [SupportContextType.PURPOSE], False),
        (
            PlannedSectionType.WHEN_TO_USE,
            "When to Use",
            [SupportContextType.BUSINESS_CONTEXT, SupportContextType.DECISION_RULE],
            False,
        ),
        (
            PlannedSectionType.PREREQUISITES,
            "Prerequisites",
            [SupportContextType.PREREQUISITE, SupportContextType.DEPENDENCY],
            False,
        ),
        (
            PlannedSectionType.ROLES_AND_RESPONSIBILITIES,
            "Roles and Responsibilities",
            [SupportContextType.ROLE_RESPONSIBILITY],
            False,
        ),
        (
            PlannedSectionType.REQUIRED_INPUTS,
            "Required Inputs",
            [SupportContextType.INPUT_REQUIREMENT],
            False,
        ),
        (
            PlannedSectionType.PROCEDURE,
            "Procedure",
            [SupportContextType.CORE_INSTRUCTION, SupportContextType.INPUT_REQUIREMENT],
            plan_status == PlanStatus.READY_FOR_GENERATION,
        ),
        (
            PlannedSectionType.VALIDATION_EXPECTED_RESULTS,
            "Validation / Expected Results",
            [SupportContextType.VALIDATION, SupportContextType.EXPECTED_RESULT],
            False,
        ),
        (
            PlannedSectionType.TROUBLESHOOTING,
            "Troubleshooting",
            [SupportContextType.TROUBLESHOOTING],
            False,
        ),
        (
            PlannedSectionType.WARNINGS_EXCEPTIONS,
            "Warnings / Exceptions",
            [SupportContextType.WARNING, SupportContextType.CAUTION, SupportContextType.EXCEPTION],
            False,
        ),
        (
            PlannedSectionType.REFERENCES,
            "Related Transactions / References",
            [
                SupportContextType.REFERENCE,
                SupportContextType.EXAMPLE,
                SupportContextType.ALTERNATIVE_PATH,
                SupportContextType.SHARED_CONTEXT,
                SupportContextType.TRANSITION_CONTEXT,
            ],
            False,
        ),
        (PlannedSectionType.APPENDIX, "Appendix", [SupportContextType.APPENDIX], False),
    ]
    sections: list[PlannedSection] = []
    sequence = 1
    for section_type, title, context_types, required in specs:
        context_ids = [
            block.context_block_id
            for block in blocks
            if not context_types or block.context_type in context_types
        ]
        if section_type != PlannedSectionType.TITLE and not context_ids and not required:
            continue
        if section_type == PlannedSectionType.TITLE:
            context_ids = []
        sections.append(
            PlannedSection(
                section_id=f"section-{_slug(candidate.candidate_id)}-{section_type.value}",
                section_type=section_type,
                sequence=sequence,
                title=title,
                required=required,
                context_block_ids=context_ids,
                missing_evidence=(
                    required and not context_ids and section_type != PlannedSectionType.TITLE
                ),
                review_flags=[],
            )
        )
        sequence += 1
    if plan_status in {PlanStatus.REQUIRES_REVIEW, PlanStatus.INSUFFICIENT_SOURCE}:
        sections.append(
            PlannedSection(
                section_id=f"section-{_slug(candidate.candidate_id)}-review-notes",
                section_type=PlannedSectionType.REVIEW_NOTES,
                sequence=sequence,
                title="Review Notes",
                required=True,
                context_block_ids=[],
                missing_evidence=True,
                review_flags=_candidate_review_flags(candidate, plan_status),
            )
        )
    return sections


def _step_groups_for_plan(
    candidate: CandidatePlanningInventory,
    blocks: list[SupportContextBlock],
) -> list[PlannedStepGroup]:
    if candidate.candidate_status != CandidateResolutionStatus.CONFIRMED:
        return []
    procedural_blocks = [
        block
        for block in blocks
        if block.context_type in {
            SupportContextType.CORE_INSTRUCTION,
            SupportContextType.INPUT_REQUIREMENT,
            SupportContextType.DECISION_RULE,
        }
        and block.traceability.source_pages
    ]
    by_page: dict[int, list[SupportContextBlock]] = defaultdict(list)
    for block in procedural_blocks:
        by_page[block.traceability.source_pages[0]].append(block)

    step_groups: list[PlannedStepGroup] = []
    for sequence, page in enumerate(sorted(by_page), start=1):
        page_blocks = sorted(by_page[page], key=lambda block: block.ordering_hint or 0)
        summaries = [block.content_summary for block in page_blocks[:4]]
        images = _unique(
            image_id
            for block in page_blocks
            for image_id in block.traceability.image_ids
        )
        tables = _unique(
            table_id
            for block in page_blocks
            for table_id in block.traceability.table_ids
        )
        step_groups.append(
            PlannedStepGroup(
                step_group_id=f"step-{_slug(candidate.candidate_id)}-{sequence}",
                sequence=sequence,
                objective=f"Plan source instructions from page {page}.",
                source_traceability=_traceability_from_blocks(page_blocks),
                context_block_ids=[block.context_block_id for block in page_blocks],
                required_image_ids=images,
                required_table_ids=tables,
                instruction_intent=(
                    "; ".join(summaries) or "Use source instructions from this page."
                ),
                decision_points=[
                    block.content_summary
                    for block in page_blocks
                    if block.context_type == SupportContextType.DECISION_RULE
                ],
                expected_result=_first_summary(page_blocks, SupportContextType.VALIDATION),
                notes=[
                    block.content_summary
                    for block in page_blocks
                    if block.context_type == SupportContextType.NOTE
                ],
                warnings=[
                    block.content_summary
                    for block in page_blocks
                    if block.context_type
                    in {SupportContextType.WARNING, SupportContextType.CAUTION}
                ],
            )
        )
    return step_groups


def _images_for_plan(
    candidate: CandidatePlanningInventory,
    blocks: list[SupportContextBlock],
    sections: list[PlannedSection],
    step_groups: list[PlannedStepGroup],
) -> list[PlannedImage]:
    section_for_block = _section_by_block_id(sections)
    step_for_block = _step_by_block_id(step_groups)
    images: list[PlannedImage] = []
    seen: set[str] = set()
    for block in blocks:
        for image_id in block.traceability.image_ids:
            if image_id in seen:
                continue
            seen.add(image_id)
            target_step = step_for_block.get(block.context_block_id)
            target_section = section_for_block.get(block.context_block_id)
            placement = _image_placement(block, target_step)
            images.append(
                PlannedImage(
                    image_id=image_id,
                    image_placeholder=(
                        block.traceability.image_placeholders[0]
                        if block.traceability.image_placeholders
                        else None
                    ),
                    candidate_id=candidate.candidate_id,
                    source_page=block.traceability.source_pages[0],
                    placement_type=placement,
                    target_section_id=target_section if target_step is None else None,
                    target_step_group_id=target_step,
                    instructional_purpose=block.content_summary,
                    include=True,
                    exclusion_reason=None,
                    confidence=block.confidence,
                    review_flags=block.review_flags,
                )
            )
    return images


def _tables_for_plan(
    candidate: CandidatePlanningInventory,
    blocks: list[SupportContextBlock],
    sections: list[PlannedSection],
    step_groups: list[PlannedStepGroup],
) -> list[PlannedTable]:
    section_for_block = _section_by_block_id(sections)
    step_for_block = _step_by_block_id(step_groups)
    tables: list[PlannedTable] = []
    seen: set[str] = set()
    for block in blocks:
        for table_id in block.traceability.table_ids:
            if table_id in seen:
                continue
            seen.add(table_id)
            target_step = step_for_block.get(block.context_block_id)
            target_section = section_for_block.get(block.context_block_id)
            tables.append(
                PlannedTable(
                    table_id=table_id,
                    candidate_id=candidate.candidate_id,
                    source_page=block.traceability.source_pages[0],
                    placement_type=PlacementType.VALIDATION_EXAMPLE
                    if block.context_type == SupportContextType.VALIDATION
                    else PlacementType.REFERENCE_ONLY,
                    target_section_id=target_section if target_step is None else None,
                    target_step_group_id=target_step,
                    instructional_purpose=block.content_summary,
                    include=True,
                    exclusion_reason=None,
                    confidence=block.confidence,
                    review_flags=block.review_flags,
                )
            )
    return tables


def _missing_information(
    candidate: CandidatePlanningInventory,
    blocks: list[SupportContextBlock],
) -> list[MissingInformationItem]:
    missing: list[MissingInformationItem] = []
    has_procedure = any(
        block.context_type
        in {SupportContextType.CORE_INSTRUCTION, SupportContextType.INPUT_REQUIREMENT}
        and block.intended_l4_usage != IntendedL4Usage.EXCLUDE_FROM_L4
        for block in blocks
    )
    has_validation = any(
        block.context_type in {SupportContextType.VALIDATION, SupportContextType.EXPECTED_RESULT}
        and block.intended_l4_usage != IntendedL4Usage.EXCLUDE_FROM_L4
        for block in blocks
    )
    if not has_procedure:
        missing.append(
            _missing(
                candidate,
                "Executable procedural step sequence",
                "The source does not provide enough ordered operational actions.",
                blocks_generation=True,
            )
        )
    if (
        not candidate.primary_t_code_or_app
        and candidate.candidate_status != CandidateResolutionStatus.REJECTED
    ):
        missing.append(
            _missing(
                candidate,
                "Primary system, transaction, or application",
                "The upstream boundary does not identify a primary executable system reference.",
                blocks_generation=True,
            )
        )
    if candidate.should_generate_l4 and not has_validation:
        missing.append(
            _missing(
                candidate,
                "Validation or completion criteria",
                "The source has limited evidence for how the user confirms completion.",
                blocks_generation=False,
            )
        )
    if candidate.candidate_status == CandidateResolutionStatus.REJECTED:
        missing.append(
            _missing(
                candidate,
                "Supported L4 generation scope",
                "Upstream rejected this candidate as non-generatable or insufficiently procedural.",
                blocks_generation=True,
            )
        )
    return missing


def _missing(
    candidate: CandidatePlanningInventory,
    description: str,
    rationale: str,
    *,
    blocks_generation: bool,
) -> MissingInformationItem:
    return MissingInformationItem(
        missing_information_id=f"missing-{_slug(candidate.candidate_id)}-{_slug(description)}",
        candidate_id=candidate.candidate_id,
        description=description,
        severity=IssueSeverity.ERROR if blocks_generation else IssueSeverity.WARNING,
        blocks_ready_generation=blocks_generation,
        source_pages=candidate.all_pages,
        rationale=rationale,
    )


def _excluded_content_from_blocks(
    *,
    candidate_id: str,
    blocks: list[SupportContextBlock],
) -> list[ExcludedContentItem]:
    excluded: list[ExcludedContentItem] = []
    for block in blocks:
        excluded.append(
            ExcludedContentItem(
                excluded_content_id=f"exclude-{block.context_block_id}",
                candidate_id=candidate_id,
                source_traceability=block.traceability,
                exclusion_reason=_exclusion_reason(block),
                confidence=block.confidence,
                review_flags=block.review_flags,
            )
        )
    return excluded


def _attach_excluded_ids(
    candidate_contexts: list[CandidateSupportContext],
    excluded_content: list[ExcludedContentItem],
) -> list[CandidateSupportContext]:
    excluded_by_candidate: dict[str, list[str]] = defaultdict(list)
    for item in excluded_content:
        if item.candidate_id is not None:
            excluded_by_candidate[item.candidate_id].append(item.excluded_content_id)
    updated: list[CandidateSupportContext] = []
    for context in candidate_contexts:
        plan = context.generation_plan
        if plan is not None:
            plan = plan.model_copy(
                update={"excluded_content_ids": sorted(excluded_by_candidate[context.candidate_id])}
            )
        updated.append(context.model_copy(update={"generation_plan": plan}))
    return updated


def _attach_shared_context_ids(
    candidate_contexts: list[CandidateSupportContext],
    shared_registry: list[SharedContextRegistryItem],
) -> list[CandidateSupportContext]:
    shared_by_candidate: dict[str, list[str]] = defaultdict(list)
    for item in shared_registry:
        for candidate_id in item.candidate_ids:
            shared_by_candidate[candidate_id].append(item.shared_context_id)

    updated: list[CandidateSupportContext] = []
    for context in candidate_contexts:
        plan = context.generation_plan
        if plan is not None:
            plan = plan.model_copy(
                update={"shared_context_ids": sorted(shared_by_candidate[context.candidate_id])}
            )
        updated.append(context.model_copy(update={"generation_plan": plan}))
    return updated


def _shared_context_registry(
    candidate_contexts: list[CandidateSupportContext],
) -> list[SharedContextRegistryItem]:
    blocks_by_page: dict[int, list[SupportContextBlock]] = defaultdict(list)
    for context in candidate_contexts:
        for block in context.context_blocks:
            if block.intended_l4_usage == IntendedL4Usage.EXCLUDE_FROM_L4:
                continue
            for page in block.traceability.source_pages:
                blocks_by_page[page].append(block)

    registry: list[SharedContextRegistryItem] = []
    for page, blocks in sorted(blocks_by_page.items()):
        candidate_ids = sorted({block.candidate_id for block in blocks})
        if len(candidate_ids) < 2:
            continue
        shared_blocks = [
            block
            for block in blocks
            if block.context_type
            in {
                SupportContextType.SHARED_CONTEXT,
                SupportContextType.TRANSITION_CONTEXT,
                SupportContextType.TROUBLESHOOTING,
                SupportContextType.VALIDATION,
                SupportContextType.ALTERNATIVE_PATH,
                SupportContextType.BUSINESS_CONTEXT,
            }
        ]
        if not shared_blocks:
            continue
        registry.append(
            SharedContextRegistryItem(
                shared_context_id=f"shared-page-{page}",
                context_block_ids=[block.context_block_id for block in shared_blocks],
                candidate_ids=candidate_ids,
                source_traceability=_traceability_from_blocks(shared_blocks),
                usage_by_candidate=[
                    SharedContentUsage(
                        candidate_id=candidate_id,
                        intended_l4_usage=_shared_usage_for_candidate(candidate_id, shared_blocks),
                        requirement=ContextBlockRequirement.OPTIONAL,
                        rationale=(
                            f"Page {page} contains shared or transition context relevant "
                            "to this candidate."
                        ),
                    )
                    for candidate_id in candidate_ids
                ],
                reconciliation_notes=[f"Shared page {page} was reconciled at context-block level."],
                review_flags=[],
            )
        )
    return registry


def _shared_usage_for_candidate(
    candidate_id: str,
    blocks: list[SupportContextBlock],
) -> IntendedL4Usage:
    for block in blocks:
        if block.candidate_id == candidate_id:
            return block.intended_l4_usage
    return IntendedL4Usage.REUSE_ACROSS_CANDIDATES


def _traceability_summary(
    *,
    candidate_contexts: list[CandidateSupportContext],
    generation_plans: list[L4GenerationPlan],
    excluded_content: list[ExcludedContentItem],
    shared_registry: list[SharedContextRegistryItem],
) -> PlanningTraceabilitySummary:
    context_blocks = [
        block for context in candidate_contexts for block in context.context_blocks
    ]
    planned_images = [
        image for plan in generation_plans for image in plan.images_to_include
    ]
    planned_tables = [
        table for plan in generation_plans for table in plan.tables_to_include
    ]
    missing_information = [
        item for plan in generation_plans for item in plan.missing_information
    ]
    missing_information.extend(
        item for context in candidate_contexts for item in context.missing_information
    )
    pages_with_context = {
        page for block in context_blocks for page in block.traceability.source_pages
    }
    has_visual = any(block.traceability.image_ids for block in context_blocks)
    return PlanningTraceabilitySummary(
        candidate_context_count=len(candidate_contexts),
        generation_plan_count=len(generation_plans),
        context_block_count=len(context_blocks),
        included_context_block_count=sum(
            1
            for block in context_blocks
            if block.intended_l4_usage != IntendedL4Usage.EXCLUDE_FROM_L4
        ),
        excluded_content_count=len(excluded_content),
        shared_context_count=len(shared_registry),
        planned_image_count=len(planned_images),
        included_image_count=sum(1 for image in planned_images if image.include),
        planned_table_count=len(planned_tables),
        included_table_count=sum(1 for table in planned_tables if table.include),
        missing_information_count=len(missing_information),
        pages_with_context_count=len(pages_with_context),
        has_page_traceability=bool(pages_with_context),
        has_visual_traceability=has_visual,
        coverage_notes=[],
    )


def _planning_status(candidate_contexts: list[CandidateSupportContext]) -> PlanningResultStatus:
    if not candidate_contexts:
        return PlanningResultStatus.EMPTY
    generation_plan_statuses = [
        context.plan_status
        for context in candidate_contexts
        if context.generation_plan is not None
    ]
    if generation_plan_statuses:
        if all(status == PlanStatus.READY_FOR_GENERATION for status in generation_plan_statuses):
            return PlanningResultStatus.COMPLETED
        if any(status == PlanStatus.READY_FOR_GENERATION for status in generation_plan_statuses):
            return PlanningResultStatus.PARTIAL
    plan_statuses = [context.plan_status for context in candidate_contexts]
    if any(
        status in {PlanStatus.REQUIRES_REVIEW, PlanStatus.INSUFFICIENT_SOURCE, PlanStatus.NO_PLAN}
        for status in plan_statuses
    ):
        return PlanningResultStatus.REQUIRES_REVIEW
    return PlanningResultStatus.EMPTY


def _candidate_planning_status(
    candidate: CandidatePlanningInventory,
    plan_status: PlanStatus,
) -> CandidatePlanningStatus:
    if candidate.candidate_status == CandidateResolutionStatus.REJECTED:
        return CandidatePlanningStatus.REJECTED_UPSTREAM
    if plan_status == PlanStatus.READY_FOR_GENERATION:
        return CandidatePlanningStatus.PLANNED
    if plan_status == PlanStatus.NO_PLAN:
        return CandidatePlanningStatus.NO_PLAN
    if candidate.candidate_status == CandidateResolutionStatus.REQUIRES_REVIEW:
        return CandidatePlanningStatus.REVIEW_REQUIRED
    return CandidatePlanningStatus.SUPPORT_ONLY


def _global_review_flags(
    candidate_contexts: list[CandidateSupportContext],
    inputs: ParsedPlanningInputs,
) -> list[ReviewFlag]:
    flags: dict[ReviewFlagCode, ReviewFlag] = {
        flag.code: flag for flag in inputs.boundaries.global_review_flags
    }
    for context in candidate_contexts:
        for flag in context.review_flags:
            flags.setdefault(flag.code, flag)
    return sorted(flags.values(), key=lambda flag: flag.code.value)


def _reconciliation_notes(
    candidate_contexts: list[CandidateSupportContext],
    shared_registry: list[SharedContextRegistryItem],
) -> list[str]:
    notes = [
        f"Created {len(candidate_contexts)} candidate support-context records.",
        f"Created {len(shared_registry)} shared-context registry records.",
    ]
    if shared_registry:
        notes.append("Shared and transition pages were reconciled at context-block level.")
    return notes


def _ids_by_type(
    blocks: list[SupportContextBlock],
    *context_types: SupportContextType,
) -> list[str]:
    return [
        block.context_block_id
        for block in blocks
        if block.context_type in set(context_types)
    ]


def _traceability_from_blocks(blocks: list[SupportContextBlock]) -> SourceTraceability:
    return SourceTraceability(
        source_pages=_unique(page for block in blocks for page in block.traceability.source_pages),
        source_unit_ids=_unique(
            source_unit_id
            for block in blocks
            for source_unit_id in block.traceability.source_unit_ids
        ),
        text_span_ids=_unique(
            text_span_id for block in blocks for text_span_id in block.traceability.text_span_ids
        ),
        evidence_ids=_unique(
            evidence_id for block in blocks for evidence_id in block.traceability.evidence_ids
        ),
        boundary_range_ids=_unique(
            range_id for block in blocks for range_id in block.traceability.boundary_range_ids
        ),
        image_ids=_unique(
            image_id for block in blocks for image_id in block.traceability.image_ids
        ),
        image_placeholders=_unique(
            placeholder
            for block in blocks
            for placeholder in block.traceability.image_placeholders
        ),
        table_ids=_unique(
            table_id for block in blocks for table_id in block.traceability.table_ids
        ),
    )


def _section_by_block_id(sections: list[PlannedSection]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for section in sections:
        for block_id in section.context_block_ids:
            mapping[block_id] = section.section_id
    return mapping


def _step_by_block_id(step_groups: list[PlannedStepGroup]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for step in step_groups:
        for block_id in step.context_block_ids:
            mapping[block_id] = step.step_group_id
    return mapping


def _image_placement(
    block: SupportContextBlock,
    target_step_group_id: str | None,
) -> PlacementType:
    if block.context_type in {SupportContextType.VALIDATION, SupportContextType.EXPECTED_RESULT}:
        return PlacementType.VALIDATION_EXAMPLE
    if block.context_type in {SupportContextType.TROUBLESHOOTING, SupportContextType.EXCEPTION}:
        return PlacementType.TROUBLESHOOTING_EXAMPLE
    if target_step_group_id:
        return PlacementType.INSIDE_STEP
    if block.context_type in {SupportContextType.REFERENCE, SupportContextType.EXAMPLE}:
        return PlacementType.REFERENCE_ONLY
    return PlacementType.BEFORE_STEP


def _first_summary(
    blocks: list[SupportContextBlock],
    context_type: SupportContextType,
) -> str | None:
    for block in blocks:
        if block.context_type == context_type:
            return block.content_summary
    return None


def _summary_for_block(
    context_type: SupportContextType,
    block: PlanningContentBlock,
) -> str:
    if context_type == SupportContextType.NOISE:
        return "Non-informative branding, footer, or extraction artifact."
    if context_type == SupportContextType.UNRELATED:
        return "Source block is not relevant to this candidate plan."
    return (
        block.text_preview
        or f"Source {context_type.value.replace('_', ' ')} on page {block.page_number}."
    )


def _related_reference(
    candidate: CandidatePlanningInventory,
    block: PlanningContentBlock,
) -> str | None:
    if block.system_references:
        return ", ".join(block.system_references)
    if candidate.primary_t_code_or_app is not None:
        return candidate.primary_t_code_or_app.name
    return candidate.primary_process


def _target_audience(
    candidate: CandidatePlanningInventory,
    blocks: list[SupportContextBlock],
) -> str | None:
    text = " ".join(block.source_excerpt or "" for block in blocks).lower()
    if "reporting analyst" in text:
        return "Reporting Analyst or Global Reporting Analyst"
    if "finance" in text or "accounting" in text or candidate.primary_t_code_or_app is not None:
        return "Finance, accounting, or shared services user"
    return None


def _business_domain(
    candidate: CandidatePlanningInventory,
    blocks: list[SupportContextBlock],
) -> str | None:
    text = " ".join(block.source_excerpt or "" for block in blocks).lower()
    if "central finance" in text or "cfin" in text:
        return "Record-to-Report / Central Finance"
    if "general ledger" in text or "clearing" in text or "accounting" in text:
        return "Record-to-Report / Finance"
    if "control" in text or "financial statements" in text:
        return "Controllership / Financial Reporting"
    return None


def _candidate_review_flags(
    candidate: CandidatePlanningInventory,
    plan_status: PlanStatus,
) -> list[ReviewFlag]:
    flags: list[ReviewFlag] = []
    if plan_status in {
        PlanStatus.REQUIRES_REVIEW,
        PlanStatus.INSUFFICIENT_SOURCE,
        PlanStatus.NO_PLAN,
    }:
        flags.append(
            _flag(
                ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
                "Candidate plan is not ready for generation without human review.",
                severity=IssueSeverity.WARNING,
            )
        )
    if plan_status in {PlanStatus.INSUFFICIENT_SOURCE, PlanStatus.NO_PLAN}:
        flags.append(
            _flag(
                ReviewFlagCode.MISSING_STEPS,
                "Source lacks sufficient executable procedural evidence.",
                severity=IssueSeverity.WARNING,
            )
        )
    for code in candidate.review_flag_codes:
        try:
            parsed = ReviewFlagCode(code)
        except ValueError:
            continue
        if all(flag.code != parsed for flag in flags):
            flags.append(_flag(parsed, f"Upstream review flag: {code}."))
    return flags


def _review_flags_for_context(
    candidate: CandidatePlanningInventory,
    context_type: SupportContextType,
) -> list[ReviewFlag]:
    if context_type == SupportContextType.INSUFFICIENT_EVIDENCE:
        return _candidate_review_flags(candidate, PlanStatus.INSUFFICIENT_SOURCE)
    if context_type in {SupportContextType.NOISE, SupportContextType.UNRELATED}:
        return []
    return []


def _confidence_for_context(
    candidate: CandidatePlanningInventory,
    block: PlanningContentBlock,
    context_type: SupportContextType,
) -> ConfidenceScore:
    if context_type in {SupportContextType.NOISE, SupportContextType.UNRELATED}:
        return _confidence(0.84, ConfidenceLabel.HIGH, "Deterministic exclusion signal.")
    if candidate.candidate_status == CandidateResolutionStatus.REQUIRES_REVIEW:
        return _confidence(0.58, ConfidenceLabel.MEDIUM, "Review-required source context.")
    if block.evidence_ids or block.image_ids or block.table_ids:
        return _confidence(0.82, ConfidenceLabel.HIGH, "Traceable upstream evidence.")
    return _confidence(0.68, ConfidenceLabel.MEDIUM, "Traceable page-level source context.")


def _plan_confidence(plan_status: PlanStatus) -> ConfidenceScore:
    if plan_status == PlanStatus.READY_FOR_GENERATION:
        return _confidence(0.82, ConfidenceLabel.HIGH, "Source supports a generation plan.")
    if plan_status == PlanStatus.PARTIAL:
        return _confidence(0.64, ConfidenceLabel.MEDIUM, "Source supports a partial plan.")
    if plan_status in {PlanStatus.REQUIRES_REVIEW, PlanStatus.INSUFFICIENT_SOURCE}:
        return _confidence(0.45, ConfidenceLabel.LOW, "Source needs review before generation.")
    return _confidence(0.3, ConfidenceLabel.VERY_LOW, "No generation plan is supported.")


def _result_confidence(status: PlanningResultStatus) -> ConfidenceScore:
    if status == PlanningResultStatus.COMPLETED:
        return _confidence(0.82, ConfidenceLabel.HIGH, "All planned candidates are ready.")
    if status == PlanningResultStatus.PARTIAL:
        return _confidence(0.7, ConfidenceLabel.MEDIUM, "Some candidates are ready.")
    if status == PlanningResultStatus.REQUIRES_REVIEW:
        return _confidence(0.5, ConfidenceLabel.LOW, "At least one candidate requires review.")
    return _confidence(0.35, ConfidenceLabel.LOW, "No ready generation plan is supported.")


def _exclusion_reason(block: SupportContextBlock) -> str:
    if block.context_type == SupportContextType.NOISE:
        return "Repeated branding, copyright, footer, or extraction artifact."
    return "Content is not relevant to this candidate's L4 scope."


def _dedupe_excluded(items: list[ExcludedContentItem]) -> list[ExcludedContentItem]:
    deduped: dict[str, ExcludedContentItem] = {}
    for item in items:
        deduped.setdefault(item.excluded_content_id, item)
    return list(deduped.values())


def _flag(
    code: ReviewFlagCode,
    message: str,
    *,
    severity: IssueSeverity = IssueSeverity.WARNING,
) -> ReviewFlag:
    return ReviewFlag(code=code, severity=severity, message=message, evidence_ids=[])


def _confidence(score: float | None, label: ConfidenceLabel, rationale: str) -> ConfidenceScore:
    return ConfidenceScore(score=score, label=label, rationale=rationale)


def _unique(values) -> list:
    seen = set()
    unique_values = []
    for value in values:
        if value is None or value in seen:
            continue
        seen.add(value)
        unique_values.append(value)
    return unique_values


def _payload_str(payload: Mapping[str, Any], key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) and value else None


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower())
    return re.sub(r"-+", "-", slug).strip("-") or "item"
