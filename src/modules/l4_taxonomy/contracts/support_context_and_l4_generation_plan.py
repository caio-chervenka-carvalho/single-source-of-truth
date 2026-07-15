"""Support-context classification and L4 generation-plan output contract."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .l4_candidate_detection import (
    ConfidenceLabel,
    ConfidenceScore,
    DocumentRoleReference,
    IssueSeverity,
    OutputStatus,
    ReviewFlag,
    SourceFileType,
    SystemReference,
)


class PlanningContractModel(BaseModel):
    """Base model for strict planning-stage records."""

    model_config = ConfigDict(extra="forbid")


class PlanningResultStatus(StrEnum):
    """Overall status for support-context classification and planning."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    REQUIRES_REVIEW = "requires_review"
    EMPTY = "empty"
    FAILED = "failed"


class PlanStatus(StrEnum):
    """Candidate-level L4 plan readiness."""

    READY_FOR_GENERATION = "ready_for_generation"
    PARTIAL = "partial"
    REQUIRES_REVIEW = "requires_review"
    INSUFFICIENT_SOURCE = "insufficient_source"
    NO_PLAN = "no_plan"


class CandidatePlanningStatus(StrEnum):
    """Candidate-level processing status in this module."""

    PLANNED = "planned"
    REVIEW_REQUIRED = "review_required"
    SUPPORT_ONLY = "support_only"
    REJECTED_UPSTREAM = "rejected_upstream"
    NO_PLAN = "no_plan"


class SupportContextType(StrEnum):
    """Semantic type of a classified support-context block."""

    PURPOSE = "purpose"
    BUSINESS_CONTEXT = "business_context"
    PREREQUISITE = "prerequisite"
    DEPENDENCY = "dependency"
    ROLE_RESPONSIBILITY = "role_responsibility"
    CORE_INSTRUCTION = "core_instruction"
    INPUT_REQUIREMENT = "input_requirement"
    DECISION_RULE = "decision_rule"
    WARNING = "warning"
    CAUTION = "caution"
    NOTE = "note"
    VALIDATION = "validation"
    EXPECTED_RESULT = "expected_result"
    TROUBLESHOOTING = "troubleshooting"
    EXCEPTION = "exception"
    ALTERNATIVE_PATH = "alternative_path"
    EXAMPLE = "example"
    DEFINITION = "definition"
    REFERENCE = "reference"
    APPENDIX = "appendix"
    SHARED_CONTEXT = "shared_context"
    TRANSITION_CONTEXT = "transition_context"
    UNRELATED = "unrelated"
    NOISE = "noise"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class IntendedL4Usage(StrEnum):
    """Instruction to downstream generation on how to use a context block."""

    INCLUDE_AS_SECTION = "include_as_section"
    INCLUDE_BEFORE_STEPS = "include_before_steps"
    INCLUDE_INSIDE_STEP = "include_inside_step"
    INCLUDE_AFTER_STEPS = "include_after_steps"
    INCLUDE_AS_WARNING = "include_as_warning"
    INCLUDE_AS_NOTE = "include_as_note"
    INCLUDE_AS_VALIDATION = "include_as_validation"
    INCLUDE_AS_TROUBLESHOOTING = "include_as_troubleshooting"
    INCLUDE_AS_APPENDIX = "include_as_appendix"
    INCLUDE_AS_REFERENCE = "include_as_reference"
    REUSE_ACROSS_CANDIDATES = "reuse_across_candidates"
    EXCLUDE_FROM_L4 = "exclude_from_l4"
    REQUIRES_REVIEW = "requires_review"


class ContextBlockRequirement(StrEnum):
    """Whether classified source context is required for the downstream L4."""

    REQUIRED = "required"
    OPTIONAL = "optional"
    EXCLUDED = "excluded"
    REVIEW_REQUIRED = "review_required"


class PlannedSectionType(StrEnum):
    """Default section categories for the planned L4 structure."""

    TITLE = "title"
    PURPOSE = "purpose"
    WHEN_TO_USE = "when_to_use"
    PREREQUISITES = "prerequisites"
    ROLES_AND_RESPONSIBILITIES = "roles_and_responsibilities"
    REQUIRED_INPUTS = "required_inputs"
    PROCEDURE = "procedure"
    VALIDATION_EXPECTED_RESULTS = "validation_expected_results"
    TROUBLESHOOTING = "troubleshooting"
    WARNINGS_EXCEPTIONS = "warnings_exceptions"
    REFERENCES = "references"
    APPENDIX = "appendix"
    REVIEW_NOTES = "review_notes"


class PlacementType(StrEnum):
    """Placement plan for images and tables."""

    BEFORE_STEP = "before_step"
    INSIDE_STEP = "inside_step"
    AFTER_STEP = "after_step"
    VALIDATION_EXAMPLE = "validation_example"
    TROUBLESHOOTING_EXAMPLE = "troubleshooting_example"
    APPENDIX = "appendix"
    REFERENCE_ONLY = "reference_only"
    EXCLUDE = "exclude"


class UpstreamPlanningArtifactReference(PlanningContractModel):
    """References to upstream artifacts consumed by this module."""

    boundary_schema_version: str = Field(description="Boundary-stage schema version.")
    boundary_diagnostics_module_version: str | None = Field(default=None)
    boundary_artifact_path: str | None = Field(default=None)
    boundary_diagnostics_artifact_path: str | None = Field(default=None)
    input_fingerprint: str | None = Field(default=None)


class SourceTraceability(PlanningContractModel):
    """Traceability references for a context block or plan item."""

    source_pages: list[int] = Field(default_factory=list)
    source_unit_ids: list[str] = Field(default_factory=list)
    text_span_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    boundary_range_ids: list[str] = Field(default_factory=list)
    image_ids: list[str] = Field(default_factory=list)
    image_placeholders: list[str] = Field(default_factory=list)
    table_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_traceability(self) -> "SourceTraceability":
        """Ensure source references are unique and internally useful."""

        list_fields = {
            "source_pages": self.source_pages,
            "source_unit_ids": self.source_unit_ids,
            "text_span_ids": self.text_span_ids,
            "evidence_ids": self.evidence_ids,
            "boundary_range_ids": self.boundary_range_ids,
            "image_ids": self.image_ids,
            "image_placeholders": self.image_placeholders,
            "table_ids": self.table_ids,
        }
        for field_name, values in list_fields.items():
            if len(values) != len(set(values)):
                raise ValueError(f"SourceTraceability.{field_name} cannot contain duplicates.")
        if any(page < 1 for page in self.source_pages):
            raise ValueError("SourceTraceability.source_pages must be positive.")
        return self


class SupportContextBlock(PlanningContractModel):
    """One classified block of context for a candidate."""

    context_block_id: str
    candidate_id: str
    context_type: SupportContextType
    intended_l4_usage: IntendedL4Usage
    requirement: ContextBlockRequirement
    traceability: SourceTraceability
    content_summary: str = Field(description="Concise source-grounded summary, not final prose.")
    source_excerpt: str | None = Field(
        default=None,
        description="Short traceable source excerpt when available.",
    )
    ordering_hint: int | None = Field(default=None, ge=0)
    related_process_or_reference: str | None = Field(default=None)
    confidence: ConfidenceScore
    review_flags: list[ReviewFlag] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_context_block(self) -> "SupportContextBlock":
        """Included blocks need source traceability; excluded blocks must be explicit."""

        has_traceability = any(
            [
                self.traceability.source_pages,
                self.traceability.source_unit_ids,
                self.traceability.evidence_ids,
                self.traceability.image_ids,
                self.traceability.table_ids,
            ]
        )
        if self.intended_l4_usage != IntendedL4Usage.EXCLUDE_FROM_L4 and not has_traceability:
            raise ValueError("Included context blocks require source traceability.")
        if self.requirement == ContextBlockRequirement.EXCLUDED:
            if self.intended_l4_usage != IntendedL4Usage.EXCLUDE_FROM_L4:
                raise ValueError("Excluded context blocks must use exclude_from_l4.")
        return self


class PlannedSection(PlanningContractModel):
    """One planned section in the future L4."""

    section_id: str
    section_type: PlannedSectionType
    sequence: int = Field(ge=1)
    title: str
    required: bool
    context_block_ids: list[str] = Field(default_factory=list)
    missing_evidence: bool = False
    review_flags: list[ReviewFlag] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_context_refs(self) -> "PlannedSection":
        """Context references must not be duplicated in one section."""

        if len(self.context_block_ids) != len(set(self.context_block_ids)):
            raise ValueError("PlannedSection.context_block_ids cannot contain duplicates.")
        return self


class PlannedStepGroup(PlanningContractModel):
    """Procedural outline for a group of future L4 steps."""

    step_group_id: str
    sequence: int = Field(ge=1)
    objective: str
    source_traceability: SourceTraceability
    context_block_ids: list[str] = Field(default_factory=list)
    required_image_ids: list[str] = Field(default_factory=list)
    required_table_ids: list[str] = Field(default_factory=list)
    instruction_intent: str = Field(description="Source-grounded intent, not final step prose.")
    decision_points: list[str] = Field(default_factory=list)
    expected_result: str | None = Field(default=None)
    notes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_step_group(self) -> "PlannedStepGroup":
        """Step groups need traceability and unique references."""

        if not self.source_traceability.source_pages:
            raise ValueError("PlannedStepGroup requires source pages.")
        for field_name in ("context_block_ids", "required_image_ids", "required_table_ids"):
            values = getattr(self, field_name)
            if len(values) != len(set(values)):
                raise ValueError(f"PlannedStepGroup.{field_name} cannot contain duplicates.")
        return self


class PlannedImage(PlanningContractModel):
    """Planned image placement for a future L4."""

    image_id: str
    image_placeholder: str | None = Field(default=None)
    candidate_id: str
    source_page: int = Field(ge=1)
    placement_type: PlacementType
    target_section_id: str | None = Field(default=None)
    target_step_group_id: str | None = Field(default=None)
    instructional_purpose: str
    include: bool
    exclusion_reason: str | None = Field(default=None)
    confidence: ConfidenceScore
    review_flags: list[ReviewFlag] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_image_placement(self) -> "PlannedImage":
        """Included images require an explicit target."""

        if self.include:
            if self.placement_type == PlacementType.EXCLUDE:
                raise ValueError("Included images cannot use exclude placement.")
            if not self.target_section_id and not self.target_step_group_id:
                raise ValueError("Included images require a target section or step group.")
        if not self.include and not self.exclusion_reason:
            raise ValueError("Excluded images require exclusion_reason.")
        return self


class PlannedTable(PlanningContractModel):
    """Planned table placement for a future L4."""

    table_id: str
    candidate_id: str
    source_page: int = Field(ge=1)
    placement_type: PlacementType
    target_section_id: str | None = Field(default=None)
    target_step_group_id: str | None = Field(default=None)
    instructional_purpose: str
    include: bool
    exclusion_reason: str | None = Field(default=None)
    confidence: ConfidenceScore
    review_flags: list[ReviewFlag] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_table_placement(self) -> "PlannedTable":
        """Included tables require an explicit target."""

        if self.include:
            if self.placement_type == PlacementType.EXCLUDE:
                raise ValueError("Included tables cannot use exclude placement.")
            if not self.target_section_id and not self.target_step_group_id:
                raise ValueError("Included tables require a target section or step group.")
        if not self.include and not self.exclusion_reason:
            raise ValueError("Excluded tables require exclusion_reason.")
        return self


class SharedContentUsage(PlanningContractModel):
    """Candidate-specific use of shared content."""

    candidate_id: str
    intended_l4_usage: IntendedL4Usage
    requirement: ContextBlockRequirement
    rationale: str


class SharedContextRegistryItem(PlanningContractModel):
    """Global registry item for shared or transition context."""

    shared_context_id: str
    context_block_ids: list[str] = Field(default_factory=list)
    candidate_ids: list[str] = Field(default_factory=list)
    source_traceability: SourceTraceability
    usage_by_candidate: list[SharedContentUsage] = Field(default_factory=list)
    reconciliation_notes: list[str] = Field(default_factory=list)
    review_flags: list[ReviewFlag] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_shared_registry_item(self) -> "SharedContextRegistryItem":
        """Shared registry entries need unique candidate and block references."""

        if len(self.context_block_ids) != len(set(self.context_block_ids)):
            raise ValueError("SharedContextRegistryItem.context_block_ids cannot duplicate.")
        if len(self.candidate_ids) != len(set(self.candidate_ids)):
            raise ValueError("SharedContextRegistryItem.candidate_ids cannot duplicate.")
        usage_candidate_ids = [usage.candidate_id for usage in self.usage_by_candidate]
        if len(usage_candidate_ids) != len(set(usage_candidate_ids)):
            raise ValueError("SharedContentUsage candidate IDs cannot duplicate.")
        if set(usage_candidate_ids) - set(self.candidate_ids):
            raise ValueError("SharedContentUsage candidate IDs must be registered.")
        return self


class MissingInformationItem(PlanningContractModel):
    """Information missing before safe downstream generation."""

    missing_information_id: str
    candidate_id: str
    description: str
    severity: IssueSeverity
    blocks_ready_generation: bool
    source_pages: list[int] = Field(default_factory=list)
    rationale: str


class ExcludedContentItem(PlanningContractModel):
    """Content excluded from downstream L4 generation."""

    excluded_content_id: str
    candidate_id: str | None = Field(default=None)
    source_traceability: SourceTraceability
    exclusion_reason: str
    confidence: ConfidenceScore
    review_flags: list[ReviewFlag] = Field(default_factory=list)


class L4GenerationPlan(PlanningContractModel):
    """Executable, traceable plan for downstream L4 JSON generation."""

    plan_id: str
    candidate_id: str
    plan_status: PlanStatus
    proposed_title: str
    primary_action: str | None = Field(default=None)
    primary_t_code_or_app: SystemReference | None = Field(default=None)
    target_audience: str | None = Field(default=None)
    business_domain: str | None = Field(default=None)
    purpose_context_block_ids: list[str] = Field(default_factory=list)
    prerequisite_context_block_ids: list[str] = Field(default_factory=list)
    dependency_context_block_ids: list[str] = Field(default_factory=list)
    role_context_block_ids: list[str] = Field(default_factory=list)
    section_sequence: list[PlannedSection] = Field(default_factory=list)
    procedure_outline: list[PlannedStepGroup] = Field(default_factory=list)
    validation_context_block_ids: list[str] = Field(default_factory=list)
    troubleshooting_context_block_ids: list[str] = Field(default_factory=list)
    warning_context_block_ids: list[str] = Field(default_factory=list)
    exception_context_block_ids: list[str] = Field(default_factory=list)
    example_context_block_ids: list[str] = Field(default_factory=list)
    appendix_context_block_ids: list[str] = Field(default_factory=list)
    images_to_include: list[PlannedImage] = Field(default_factory=list)
    tables_to_include: list[PlannedTable] = Field(default_factory=list)
    shared_context_ids: list[str] = Field(default_factory=list)
    excluded_content_ids: list[str] = Field(default_factory=list)
    missing_information: list[MissingInformationItem] = Field(default_factory=list)
    source_traceability: SourceTraceability
    review_flags: list[ReviewFlag] = Field(default_factory=list)
    confidence: ConfidenceScore

    @model_validator(mode="after")
    def validate_generation_plan(self) -> "L4GenerationPlan":
        """Enforce candidate-level plan invariants."""

        section_ids = [section.section_id for section in self.section_sequence]
        if len(section_ids) != len(set(section_ids)):
            raise ValueError("L4GenerationPlan section IDs cannot duplicate.")
        section_sequences = [section.sequence for section in self.section_sequence]
        if len(section_sequences) != len(set(section_sequences)):
            raise ValueError("L4GenerationPlan section sequence values must be unique.")
        step_ids = [step.step_group_id for step in self.procedure_outline]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("L4GenerationPlan step group IDs cannot duplicate.")

        if self.plan_status == PlanStatus.READY_FOR_GENERATION:
            if not self.procedure_outline:
                raise ValueError("ready_for_generation plans require procedure_outline.")
            if any(item.blocks_ready_generation for item in self.missing_information):
                raise ValueError(
                    "ready_for_generation plans cannot have blocking missing information."
                )
            if not any(
                section.section_type == PlannedSectionType.PROCEDURE
                for section in self.section_sequence
            ):
                raise ValueError("ready_for_generation plans require a procedure section.")

        context_lists = [
            self.purpose_context_block_ids,
            self.prerequisite_context_block_ids,
            self.dependency_context_block_ids,
            self.role_context_block_ids,
            self.validation_context_block_ids,
            self.troubleshooting_context_block_ids,
            self.warning_context_block_ids,
            self.exception_context_block_ids,
            self.example_context_block_ids,
            self.appendix_context_block_ids,
        ]
        for values in context_lists:
            if len(values) != len(set(values)):
                raise ValueError("Plan context block reference lists cannot duplicate values.")
        return self


class CandidateSupportContext(PlanningContractModel):
    """Candidate-level support-context classification and optional generation plan."""

    candidate_id: str
    candidate_title: str
    candidate_planning_status: CandidatePlanningStatus
    context_blocks: list[SupportContextBlock] = Field(default_factory=list)
    generation_plan: L4GenerationPlan | None = Field(default=None)
    plan_status: PlanStatus
    missing_information: list[MissingInformationItem] = Field(default_factory=list)
    review_flags: list[ReviewFlag] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_candidate_context(self) -> "CandidateSupportContext":
        """Keep candidate context and nested plan aligned."""

        block_ids = [block.context_block_id for block in self.context_blocks]
        if len(block_ids) != len(set(block_ids)):
            raise ValueError("Candidate context block IDs cannot duplicate.")
        for block in self.context_blocks:
            if block.candidate_id != self.candidate_id:
                raise ValueError("Context block candidate_id must match candidate context.")
        if self.generation_plan is None:
            if self.plan_status != PlanStatus.NO_PLAN:
                raise ValueError("Candidate contexts without a generation_plan must be no_plan.")
        else:
            if self.generation_plan.candidate_id != self.candidate_id:
                raise ValueError("Nested generation_plan candidate_id must match context.")
            if self.generation_plan.plan_status != self.plan_status:
                raise ValueError("Candidate plan_status must match nested generation_plan.")
        return self


class PlanningTraceabilitySummary(PlanningContractModel):
    """Traceability coverage summary for planning-stage output."""

    candidate_context_count: int = Field(ge=0)
    generation_plan_count: int = Field(ge=0)
    context_block_count: int = Field(ge=0)
    included_context_block_count: int = Field(ge=0)
    excluded_content_count: int = Field(ge=0)
    shared_context_count: int = Field(ge=0)
    planned_image_count: int = Field(ge=0)
    included_image_count: int = Field(ge=0)
    planned_table_count: int = Field(ge=0)
    included_table_count: int = Field(ge=0)
    missing_information_count: int = Field(ge=0)
    pages_with_context_count: int = Field(ge=0)
    has_page_traceability: bool
    has_visual_traceability: bool
    coverage_notes: list[str] = Field(default_factory=list)


class SupportContextPlanningMetadata(PlanningContractModel):
    """Source and execution metadata for the planning module."""

    source_file_type: SourceFileType
    page_count: int = Field(ge=1)
    processed_text_path: str | None = Field(default=None)
    processed_images_dir: str | None = Field(default=None)
    source_document_id: str | None = Field(default=None)
    source_schema_version: str | None = Field(default=None)
    used_ai: bool
    fallback_used: bool
    ai_model_name: str | None = Field(default=None)
    retry_count: int = Field(default=0, ge=0)
    notes: list[str] = Field(default_factory=list)


class SupportContextPlanningDiagnostics(PlanningContractModel):
    """Non-secret diagnostics for the planning module."""

    ai_attempted: bool
    validation_error_count: int = Field(default=0, ge=0)
    repair_attempt_count: int = Field(default=0, ge=0)
    fallback_reason: str | None = Field(default=None)
    analyzed_page_count: int = Field(ge=0)
    input_validation_notes: list[str] = Field(default_factory=list)
    ai_validation_failures: list[str] = Field(default_factory=list)
    reconciliation_notes: list[str] = Field(default_factory=list)


class SupportContextAndL4PlanResult(PlanningContractModel):
    """Top-level support-context classification and L4 generation-plan result."""

    schema_version: Literal["support_context_and_l4_generation_plan.v1"] = Field(
        default="support_context_and_l4_generation_plan.v1"
    )
    status: OutputStatus
    planning_status: PlanningResultStatus
    document_id: str
    source_file_name: str
    document_role: DocumentRoleReference
    upstream_artifacts: UpstreamPlanningArtifactReference
    candidate_contexts: list[CandidateSupportContext] = Field(default_factory=list)
    generation_plans: list[L4GenerationPlan] = Field(default_factory=list)
    excluded_content: list[ExcludedContentItem] = Field(default_factory=list)
    shared_context_registry: list[SharedContextRegistryItem] = Field(default_factory=list)
    global_review_flags: list[ReviewFlag] = Field(default_factory=list)
    confidence_summary: ConfidenceScore
    traceability_summary: PlanningTraceabilitySummary
    metadata: SupportContextPlanningMetadata
    diagnostics: SupportContextPlanningDiagnostics

    @model_validator(mode="after")
    def validate_result(self) -> "SupportContextAndL4PlanResult":
        """Enforce cross-record consistency for the final result."""

        self._validate_candidate_and_plan_ids()
        self._validate_context_references()
        self._validate_shared_registry()
        self._validate_traceability_summary()
        return self

    def _validate_candidate_and_plan_ids(self) -> None:
        candidate_ids = [context.candidate_id for context in self.candidate_contexts]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("candidate_contexts candidate_id values must be unique.")

        generation_plan_ids = [plan.plan_id for plan in self.generation_plans]
        if len(generation_plan_ids) != len(set(generation_plan_ids)):
            raise ValueError("generation_plans plan_id values must be unique.")
        generation_candidate_ids = [plan.candidate_id for plan in self.generation_plans]
        if len(generation_candidate_ids) != len(set(generation_candidate_ids)):
            raise ValueError("generation_plans candidate_id values must be unique.")

        nested_plans = [
            context.generation_plan
            for context in self.candidate_contexts
            if context.generation_plan is not None
        ]
        nested_plan_ids = [plan.plan_id for plan in nested_plans]
        if set(generation_plan_ids) != set(nested_plan_ids):
            raise ValueError("top-level generation_plans must match nested generation plans.")

        plan_candidate_ids = set(generation_candidate_ids)
        context_candidate_ids = set(candidate_ids)
        if plan_candidate_ids - context_candidate_ids:
            raise ValueError("generation_plans cannot reference unknown candidate contexts.")

    def _validate_context_references(self) -> None:
        block_ids = [
            block.context_block_id
            for context in self.candidate_contexts
            for block in context.context_blocks
        ]
        if len(block_ids) != len(set(block_ids)):
            raise ValueError("context_block_id values must be globally unique.")
        known_block_ids = set(block_ids)
        known_excluded_ids = {item.excluded_content_id for item in self.excluded_content}
        known_shared_ids = {item.shared_context_id for item in self.shared_context_registry}

        for plan in self.generation_plans:
            plan_context_refs = set(plan.purpose_context_block_ids)
            plan_context_refs.update(plan.prerequisite_context_block_ids)
            plan_context_refs.update(plan.dependency_context_block_ids)
            plan_context_refs.update(plan.role_context_block_ids)
            plan_context_refs.update(plan.validation_context_block_ids)
            plan_context_refs.update(plan.troubleshooting_context_block_ids)
            plan_context_refs.update(plan.warning_context_block_ids)
            plan_context_refs.update(plan.exception_context_block_ids)
            plan_context_refs.update(plan.example_context_block_ids)
            plan_context_refs.update(plan.appendix_context_block_ids)
            for section in plan.section_sequence:
                plan_context_refs.update(section.context_block_ids)
            for step in plan.procedure_outline:
                plan_context_refs.update(step.context_block_ids)
            if plan_context_refs - known_block_ids:
                raise ValueError("generation plan references unknown context_block_ids.")
            if set(plan.excluded_content_ids) - known_excluded_ids:
                raise ValueError("generation plan references unknown excluded_content_ids.")
            if set(plan.shared_context_ids) - known_shared_ids:
                raise ValueError("generation plan references unknown shared_context_ids.")

    def _validate_shared_registry(self) -> None:
        known_blocks = {
            block.context_block_id
            for context in self.candidate_contexts
            for block in context.context_blocks
        }
        known_candidates = {context.candidate_id for context in self.candidate_contexts}
        for shared in self.shared_context_registry:
            if set(shared.context_block_ids) - known_blocks:
                raise ValueError("shared registry references unknown context blocks.")
            if set(shared.candidate_ids) - known_candidates:
                raise ValueError("shared registry references unknown candidates.")

    def _validate_traceability_summary(self) -> None:
        context_blocks = [
            block for context in self.candidate_contexts for block in context.context_blocks
        ]
        planned_images = [
            image for plan in self.generation_plans for image in plan.images_to_include
        ]
        planned_tables = [
            table for plan in self.generation_plans for table in plan.tables_to_include
        ]
        missing_information = [
            item for plan in self.generation_plans for item in plan.missing_information
        ]
        missing_information.extend(
            item
            for context in self.candidate_contexts
            for item in context.missing_information
        )
        pages_with_context = {
            page for block in context_blocks for page in block.traceability.source_pages
        }
        expected = {
            "candidate_context_count": len(self.candidate_contexts),
            "generation_plan_count": len(self.generation_plans),
            "context_block_count": len(context_blocks),
            "included_context_block_count": sum(
                1
                for block in context_blocks
                if block.intended_l4_usage != IntendedL4Usage.EXCLUDE_FROM_L4
            ),
            "excluded_content_count": len(self.excluded_content),
            "shared_context_count": len(self.shared_context_registry),
            "planned_image_count": len(planned_images),
            "included_image_count": sum(1 for image in planned_images if image.include),
            "planned_table_count": len(planned_tables),
            "included_table_count": sum(1 for table in planned_tables if table.include),
            "missing_information_count": len(missing_information),
            "pages_with_context_count": len(pages_with_context),
        }
        for field_name, expected_value in expected.items():
            if getattr(self.traceability_summary, field_name) != expected_value:
                raise ValueError(f"traceability_summary.{field_name} must equal {expected_value}.")

        if self.traceability_summary.has_page_traceability != bool(pages_with_context):
            raise ValueError("traceability_summary.has_page_traceability is inconsistent.")
        has_visual = any(block.traceability.image_ids for block in context_blocks)
        if self.traceability_summary.has_visual_traceability != has_visual:
            raise ValueError("traceability_summary.has_visual_traceability is inconsistent.")


def confidence(score: float | None, label: ConfidenceLabel, rationale: str) -> ConfidenceScore:
    """Create a standard confidence object for planning helpers."""

    return ConfidenceScore(score=score, label=label, rationale=rationale)
