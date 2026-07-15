"""Normalized L4 generation output contract."""

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .l4_candidate_detection import (
    IssueSeverity,
    SourceFileType,
    SystemReference,
)
from .support_context_and_l4_generation_plan import SourceTraceability


class NormalizedL4ContractModel(BaseModel):
    """Base model for strict normalized-L4 records."""

    model_config = ConfigDict(extra="forbid")


class L4DocumentStatus(StrEnum):
    """Readiness status for one normalized L4 document."""

    READY_FOR_DOCX = "ready_for_docx"
    READY_WITH_WARNINGS = "ready_with_warnings"
    REQUIRES_REVIEW = "requires_review"
    BLOCKED = "blocked"


class GenerationStatus(StrEnum):
    """Overall status for a normalized-L4 generation run."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    REQUIRES_REVIEW = "requires_review"
    BLOCKED = "blocked"
    EMPTY = "empty"
    FAILED = "failed"


class CoverageStatus(StrEnum):
    """Coverage state for one required source item."""

    PRESERVED = "preserved"
    MERGED = "merged"
    REWRITTEN = "rewritten"
    REPRESENTED_BY_IMAGE = "represented_by_image"
    INTENTIONALLY_EXCLUDED = "intentionally_excluded"
    MISSING = "missing"
    UNCERTAIN = "uncertain"


class ValidationCheckStatus(StrEnum):
    """Status of one quality validation check."""

    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"


class NormalizedL4ReviewFlagCode(StrEnum):
    """Review flags raised by normalized L4 generation and validation."""

    MISSING_REQUIRED_INFORMATION = "missing_required_information"
    UNSUPPORTED_GENERATED_CLAIM = "unsupported_generated_claim"
    INCOMPLETE_PROCEDURE = "incomplete_procedure"
    INCORRECT_INSTRUCTION_ORDER = "incorrect_instruction_order"
    MULTIPLE_ACTIONS_DETECTED = "multiple_actions_detected"
    PRIMARY_PROCESS_DRIFT = "primary_process_drift"
    MISSING_IMAGE = "missing_image"
    UNREGISTERED_IMAGE_PLACEHOLDER = "unregistered_image_placeholder"
    IMAGE_PLACEMENT_UNCERTAIN = "image_placement_uncertain"
    IMAGE_CONTEXT_MISMATCH = "image_context_mismatch"
    MISSING_VALIDATION_STEP = "missing_validation_step"
    MISSING_WARNING = "missing_warning"
    SHARED_CONTEXT_UNCERTAIN = "shared_context_uncertain"
    CONFLICTING_SOURCE_INFORMATION = "conflicting_source_information"
    WEAK_SOURCE_EVIDENCE = "weak_source_evidence"
    TRAINING_CONVERSION_UNCERTAIN = "training_conversion_uncertain"
    SOURCE_TEXT_CORRUPTION = "source_text_corruption"
    ENCODING_ISSUE = "encoding_issue"
    COMPLETENESS_VALIDATION_FAILED = "completeness_validation_failed"
    GROUNDEDNESS_VALIDATION_FAILED = "groundedness_validation_failed"
    PROCEDURE_VALIDATION_FAILED = "procedure_validation_failed"
    HUMAN_REVIEW_REQUIRED = "human_review_required"
    AI_GENERATION_FAILED = "ai_generation_failed"
    RETRY_EXHAUSTED = "retry_exhausted"


class NormalizedL4ReviewFlag(NormalizedL4ContractModel):
    """Structured reviewer-facing issue."""

    code: NormalizedL4ReviewFlagCode
    severity: IssueSeverity
    message: str
    candidate_id: str | None = None
    affected_section: str | None = None
    source_evidence: SourceTraceability | None = None
    generated_content_reference: str | None = None
    recommended_action: str | None = None


class NormalizedTextBlock(NormalizedL4ContractModel):
    """Word-ready normalized text with lightweight metadata."""

    normalized_text: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class SupportInformation(NormalizedL4ContractModel):
    """Support information and context for a normalized L4."""

    introduction_purpose: NormalizedTextBlock = Field(default_factory=NormalizedTextBlock)
    sub_process_general_concepts: NormalizedTextBlock = Field(default_factory=NormalizedTextBlock)
    exceptions_and_troubleshooting: NormalizedTextBlock = Field(default_factory=NormalizedTextBlock)
    appendix: NormalizedTextBlock = Field(default_factory=NormalizedTextBlock)


class ImageRegistryItem(NormalizedL4ContractModel):
    """One image that appears in normalized L4 text."""

    image_id: str
    placeholder: str
    path: str
    source_page: int = Field(ge=1)
    placement_type: str
    target_section_id: str | None = None
    target_step_group_id: str | None = None
    instructional_purpose: str
    visual_description: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    traceability: SourceTraceability

    @model_validator(mode="after")
    def validate_placeholder(self) -> "ImageRegistryItem":
        """Ensure image placeholders use the downstream replacement form."""

        if not self.placeholder.startswith("{{") or not self.placeholder.endswith("}}"):
            raise ValueError("ImageRegistryItem.placeholder must use {{image_id}} form.")
        return self


class TableRegistryItem(NormalizedL4ContractModel):
    """One table planned for normalized L4 output."""

    table_id: str
    source_page: int = Field(ge=1)
    placement_type: str
    target_section_id: str | None = None
    target_step_group_id: str | None = None
    instructional_purpose: str
    normalized_summary: str | None = None
    traceability: SourceTraceability


class L4InstructionalInformation(NormalizedL4ContractModel):
    """The executable L4 instructional body."""

    primary_action: str
    primary_t_code_or_app: SystemReference | None = None
    normalized_text: str
    images: dict[str, ImageRegistryItem] = Field(default_factory=dict)
    tables: dict[str, TableRegistryItem] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_image_placeholders(self) -> "L4InstructionalInformation":
        """Ensure image placeholders and image registry entries match."""

        placeholders = _find_placeholders(self.normalized_text)
        registered = {item.placeholder for item in self.images.values()}
        unregistered = placeholders - registered
        unused = registered - placeholders
        if unregistered:
            raise ValueError("normalized_text contains unregistered image placeholders.")
        if unused:
            raise ValueError("image registry contains placeholders not present in normalized_text.")
        for placeholder in registered:
            if self.normalized_text.count(placeholder) != 1:
                raise ValueError("image placeholders must appear exactly once.")
        return self


class TraceabilityReference(NormalizedL4ContractModel):
    """Traceability references for generated content."""

    candidate_id: str
    generation_plan_id: str
    context_block_ids: list[str] = Field(default_factory=list)
    source_traceability: SourceTraceability = Field(default_factory=SourceTraceability)
    image_ids: list[str] = Field(default_factory=list)
    table_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_refs(self) -> "TraceabilityReference":
        """Keep traceability references unique inside each record."""

        for field_name in ("context_block_ids", "image_ids", "table_ids"):
            values = getattr(self, field_name)
            if len(values) != len(set(values)):
                raise ValueError(f"TraceabilityReference.{field_name} cannot duplicate values.")
        return self


class NormalizedL4Traceability(NormalizedL4ContractModel):
    """Section-level traceability for a normalized L4 document."""

    introduction_purpose: TraceabilityReference
    sub_process_general_concepts: TraceabilityReference
    exceptions_and_troubleshooting: TraceabilityReference
    appendix: TraceabilityReference
    l4_instructional_content: TraceabilityReference
    image_placements: dict[str, TraceabilityReference] = Field(default_factory=dict)
    validation_statements: list[TraceabilityReference] = Field(default_factory=list)
    warnings_and_tips: list[TraceabilityReference] = Field(default_factory=list)


class CoverageItem(NormalizedL4ContractModel):
    """Information-loss coverage result for one required source item."""

    coverage_item_id: str
    item_type: str
    source_reference_id: str
    required: bool
    status: CoverageStatus
    generated_content_reference: str | None = None
    explanation: str
    traceability: SourceTraceability


class ValidationFinding(NormalizedL4ContractModel):
    """One quality validation finding."""

    finding_id: str
    severity: IssueSeverity
    code: NormalizedL4ReviewFlagCode
    message: str
    affected_section: str | None = None
    source_evidence: SourceTraceability | None = None
    generated_content_reference: str | None = None
    repairable: bool = True


class ValidationCheckResult(NormalizedL4ContractModel):
    """Result of one validation family."""

    status: ValidationCheckStatus
    findings: list[ValidationFinding] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class QualityValidation(NormalizedL4ContractModel):
    """Quality validation summary for one normalized L4."""

    completeness: ValidationCheckResult
    groundedness: ValidationCheckResult
    procedure_integrity: ValidationCheckResult
    image_placement: ValidationCheckResult
    coverage_report: list[CoverageItem] = Field(default_factory=list)
    repair_attempt_count: int = Field(default=0, ge=0)
    validation_passed: bool
    summary: str


class NormalizedL4Metadata(NormalizedL4ContractModel):
    """Source and execution metadata for a normalized L4 document."""

    source_file_type: SourceFileType
    page_count: int = Field(ge=1)
    processed_text_path: str | None = None
    processed_images_dir: str | None = None
    source_document_id: str | None = None
    source_schema_version: str | None = None
    used_ai: bool
    ai_model_name: str | None = None
    retry_count: int = Field(default=0, ge=0)
    repair_attempt_count: int = Field(default=0, ge=0)
    notes: list[str] = Field(default_factory=list)


class NormalizedL4Document(NormalizedL4ContractModel):
    """Word-ready normalized L4 JSON document."""

    schema_version: Literal["normalized_l4.v1"] = Field(default="normalized_l4.v1")
    l4_document_id: str
    candidate_id: str
    generation_plan_id: str
    source_document_id: str
    source_file_name: str
    document_status: L4DocumentStatus
    l4_title: str
    support_information: SupportInformation
    l4_information: L4InstructionalInformation
    traceability: NormalizedL4Traceability
    quality_validation: QualityValidation
    review_flags: list[NormalizedL4ReviewFlag] = Field(default_factory=list)
    metadata: NormalizedL4Metadata

    @model_validator(mode="after")
    def validate_single_candidate_document(self) -> "NormalizedL4Document":
        """Ensure all traceability records remain scoped to this candidate."""

        traceability_records = [
            self.traceability.introduction_purpose,
            self.traceability.sub_process_general_concepts,
            self.traceability.exceptions_and_troubleshooting,
            self.traceability.appendix,
            self.traceability.l4_instructional_content,
            *self.traceability.image_placements.values(),
            *self.traceability.validation_statements,
            *self.traceability.warnings_and_tips,
        ]
        for record in traceability_records:
            if record.candidate_id != self.candidate_id:
                raise ValueError("All traceability records must match document candidate_id.")
            if record.generation_plan_id != self.generation_plan_id:
                raise ValueError("All traceability records must match document generation_plan_id.")
        return self


class GeneratedL4ManifestEntry(NormalizedL4ContractModel):
    """Manifest entry for one persisted normalized L4 document."""

    candidate_id: str
    l4_document_id: str
    output_path: str
    document_status: L4DocumentStatus


class BlockedCandidateManifestEntry(NormalizedL4ContractModel):
    """Manifest entry for a candidate that did not produce a usable L4 file."""

    candidate_id: str
    generation_plan_id: str | None = None
    reason: str
    review_flags: list[NormalizedL4ReviewFlag] = Field(default_factory=list)


class SkippedCandidateManifestEntry(NormalizedL4ContractModel):
    """Manifest entry for an upstream candidate intentionally skipped by this stage."""

    candidate_id: str
    generation_plan_id: str | None = None
    reason: str
    review_flags: list[NormalizedL4ReviewFlag] = Field(default_factory=list)


class NormalizedL4GenerationManifest(NormalizedL4ContractModel):
    """Manifest returned by the public normalized L4 generation API."""

    schema_version: Literal["normalized_l4_generation_manifest.v1"] = Field(
        default="normalized_l4_generation_manifest.v1"
    )
    document_id: str
    source_file_name: str
    generation_status: GenerationStatus
    generated_l4_count: int = Field(ge=0)
    generated_l4_documents: list[GeneratedL4ManifestEntry] = Field(default_factory=list)
    blocked_candidates: list[BlockedCandidateManifestEntry] = Field(default_factory=list)
    skipped_candidates: list[SkippedCandidateManifestEntry] = Field(default_factory=list)
    review_flags: list[NormalizedL4ReviewFlag] = Field(default_factory=list)
    diagnostics_path: str | None = None
    manifest_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_counts(self) -> "NormalizedL4GenerationManifest":
        """Keep manifest counts consistent with listed outputs."""

        if self.generated_l4_count != len(self.generated_l4_documents):
            raise ValueError("generated_l4_count must equal generated_l4_documents length.")
        candidate_ids = [entry.candidate_id for entry in self.generated_l4_documents]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("Generated manifest entries cannot duplicate candidate_id.")
        l4_document_ids = [entry.l4_document_id for entry in self.generated_l4_documents]
        if len(l4_document_ids) != len(set(l4_document_ids)):
            raise ValueError("Generated manifest entries cannot duplicate l4_document_id.")
        return self


def _find_placeholders(text: str) -> set[str]:
    parts = text.split("{{")
    placeholders: set[str] = set()
    for part in parts[1:]:
        name, marker, _remainder = part.partition("}}")
        if marker and name.startswith("image_"):
            placeholders.add(f"{{{{{name}}}}}")
    return placeholders
