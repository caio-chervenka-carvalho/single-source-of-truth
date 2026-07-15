"""Implementation-ready L4 candidate detection output contract.

These Pydantic models validate candidate-detection outputs only. They do not implement document
role classification, candidate detection, boundary detection, support-context classification,
generation, validation agents, rendering, prompts, LLM calls, LangChain, or LangGraph behavior.
"""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ContractModel(BaseModel):
    """Base model for strict contract records."""

    model_config = ConfigDict(extra="forbid")


class OutputStatus(StrEnum):
    """Lifecycle status for a contract output artifact."""

    CONTRACT_EXAMPLE = "contract_example"
    DRAFT_REQUIRES_MANUAL_REVIEW = "draft_requires_manual_review"
    REVIEWED_GOLD = "reviewed_gold"
    IMPLEMENTATION_OUTPUT = "implementation_output"


class ConfidenceLabel(StrEnum):
    """Qualitative confidence labels used with optional numeric scores."""

    VERY_HIGH = "very_high"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    VERY_LOW = "very_low"
    UNKNOWN = "unknown"


class CandidateType(StrEnum):
    """Candidate or mention category."""

    PRIMARY_L4_CANDIDATE = "primary_l4_candidate"
    SUPPORTING_PROCESS = "supporting_process"
    REFERENCE_CANDIDATE = "reference_candidate"
    COMPOUND_CANDIDATE = "compound_candidate"
    REJECTED_CANDIDATE = "rejected_candidate"
    NON_L4_MENTION = "non_l4_mention"


class EvidenceType(StrEnum):
    """Source evidence category."""

    HEADING = "heading"
    TEXT_SPAN = "text_span"
    NUMBERED_STEP = "numbered_step"
    BULLET_LIST = "bullet_list"
    IMAGE_PLACEHOLDER = "image_placeholder"
    IMAGE_DESCRIPTION = "image_description"
    TABLE = "table"
    METADATA = "metadata"
    PAGE_MARKER = "page_marker"


class GenerationPriority(StrEnum):
    """Downstream L4 generation priority."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NONE = "none"


class IssueSeverity(StrEnum):
    """Severity for review flags and validation issues."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class ReviewFlagCode(StrEnum):
    """Standard review flag categories for candidate-detection outputs."""

    AMBIGUOUS_CANDIDATE = "ambiguous_candidate"
    WEAK_PROCEDURAL_EVIDENCE = "weak_procedural_evidence"
    MULTIPLE_PROCESSES_IN_CANDIDATE = "multiple_processes_in_candidate"
    SUPPORTING_TCODE_ONLY = "supporting_tcode_only"
    INSUFFICIENT_BOUNDARY_EVIDENCE = "insufficient_boundary_evidence"
    MISSING_STEPS = "missing_steps"
    MISSING_SCREENSHOTS = "missing_screenshots"
    MOSTLY_CONCEPTUAL = "mostly_conceptual"
    MOSTLY_TRAINING_MATERIAL = "mostly_training_material"
    MOSTLY_IMAGE_BASED = "mostly_image_based"
    REQUIRES_HUMAN_REVIEW = "requires_human_review"


class SystemReferenceType(StrEnum):
    """Type of referenced enterprise system, transaction, app, or artifact."""

    T_CODE = "t_code"
    SAP_APP = "sap_app"
    REPORT = "report"
    SYSTEM = "system"
    COURSE = "course"
    OTHER = "other"


class SystemReferenceRole(StrEnum):
    """Role a system reference plays in a candidate decision."""

    PRIMARY = "primary"
    SUPPORTING = "supporting"
    MENTIONED_ONLY = "mentioned_only"


class DocumentRole(StrEnum):
    """Document-role categories consumed by candidate detection."""

    SINGLE_L4 = "single_l4"
    MULTI_L4 = "multi_l4"
    TRAINING_REFERENCE = "training_reference"
    WORKSHOP_WEAK_SOURCE = "workshop_weak_source"
    UNKNOWN = "unknown"


class DecisionStatus(StrEnum):
    """Status of a decision represented by an upstream or local contract record."""

    COMPLETED = "completed"
    AMBIGUOUS = "ambiguous"
    ABSTAINED = "abstained"


class RejectionReasonCode(StrEnum):
    """Structured reasons why a candidate should not proceed to L4 generation."""

    NOT_PROCEDURAL = "not_procedural"
    SUPPORTING_REFERENCE_ONLY = "supporting_reference_only"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    MOSTLY_TRAINING_MATERIAL = "mostly_training_material"
    MOSTLY_CONCEPTUAL = "mostly_conceptual"
    MOSTLY_IMAGE_BASED = "mostly_image_based"
    COMPOUND_SCOPE = "compound_scope"
    DUPLICATE_CANDIDATE = "duplicate_candidate"
    OUT_OF_SCOPE = "out_of_scope"
    OTHER = "other"


class SourceFileType(StrEnum):
    """Supported processed source file types."""

    PDF = "pdf"
    DOCX = "docx"
    PPTX = "pptx"
    UNKNOWN = "unknown"


class ConfidenceScore(ContractModel):
    """Confidence score, label, and rationale for auditable decisions."""

    score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional numeric confidence score from 0.0 to 1.0.",
    )
    label: ConfidenceLabel = Field(description="Qualitative confidence label.")
    rationale: str | None = Field(default=None, description="Short reason for the confidence.")


class ReviewFlag(ContractModel):
    """Standard review flag raised when evidence is incomplete or ambiguous."""

    code: ReviewFlagCode = Field(description="Standard review flag category.")
    severity: IssueSeverity = Field(description="Severity of the review flag.")
    message: str = Field(description="Reviewer-facing explanation of the flag.")
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="Evidence IDs related to this flag, when available.",
    )


class SystemReference(ContractModel):
    """Reference to a system, SAP transaction, application, report, or course."""

    name: str = Field(description="Display name such as F.13, F-03, FB02, FAGLL03, or ZFIN60.")
    reference_type: SystemReferenceType = Field(description="Type of referenced system artifact.")
    role: SystemReferenceRole = Field(description="How this reference relates to the candidate.")
    description: str | None = Field(
        default=None,
        description="Optional description of why the reference matters.",
    )


class TCodeReference(SystemReference):
    """SAP transaction-code reference."""

    reference_type: Literal[SystemReferenceType.T_CODE] = Field(
        default=SystemReferenceType.T_CODE,
        description="Fixed system reference type for SAP transaction codes.",
    )


class DocumentRoleReference(ContractModel):
    """Reference to document-role classification consumed by candidate detection."""

    primary_role: DocumentRole = Field(description="Primary role assigned to the source document.")
    roles: list[DocumentRole] = Field(
        default_factory=list,
        description="All applicable role labels for the source document.",
    )
    status: DecisionStatus = Field(description="Status of the document-role decision.")
    confidence: ConfidenceScore = Field(description="Confidence in the document-role reference.")
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="Evidence IDs supporting the document-role reference.",
    )
    notes: list[str] = Field(default_factory=list, description="Document-role notes.")


class EvidenceSpan(ContractModel):
    """Traceable evidence supporting a candidate decision."""

    evidence_id: str = Field(description="Stable evidence identifier within the result.")
    evidence_type: EvidenceType = Field(description="Type of source evidence.")
    page_number: int | None = Field(
        default=None,
        ge=1,
        description="One-based source page number, if available.",
    )
    source_unit_id: str | None = Field(
        default=None,
        description="Stable extraction source-unit identifier, if available.",
    )
    line_start: int | None = Field(
        default=None,
        ge=1,
        description="One-based line start in extracted text, if available.",
    )
    line_end: int | None = Field(
        default=None,
        ge=1,
        description="One-based line end in extracted text, if available.",
    )
    heading: str | None = Field(default=None, description="Nearest source heading.")
    text_snippet: str | None = Field(default=None, description="Short source text excerpt.")
    image_id: str | None = Field(default=None, description="Processed image identifier.")
    image_placeholder: str | None = Field(
        default=None,
        description="Image placeholder from extracted text, such as {{image_001}}.",
    )
    image_description: str | None = Field(
        default=None,
        description="Visual description produced by the upstream extraction pipeline.",
    )
    table_reference: str | None = Field(default=None, description="Table identifier or label.")
    confidence: ConfidenceScore = Field(description="Confidence that this evidence is relevant.")

    @model_validator(mode="after")
    def validate_evidence_source_mapping(self) -> "EvidenceSpan":
        """Evidence must be tied back to an extracted source unit."""

        if (
            self.line_start is not None
            and self.line_end is not None
            and self.line_end < self.line_start
        ):
            raise ValueError("EvidenceSpan line_end cannot be before line_start.")

        if not any(
            [
                self.page_number,
                self.source_unit_id,
                self.image_id,
                self.image_placeholder,
                self.table_reference,
            ]
        ):
            raise ValueError(
                "EvidenceSpan must include page_number, source_unit_id, image_id, "
                "image_placeholder, or table_reference."
            )
        return self


class BoundaryHint(ContractModel):
    """Initial source-boundary hint for downstream boundary detection."""

    start_page: int | None = Field(default=None, ge=1, description="Likely start page.")
    end_page: int | None = Field(default=None, ge=1, description="Likely end page.")
    included_pages: list[int] = Field(
        default_factory=list,
        description="Pages likely included in the candidate boundary.",
    )
    excluded_pages: list[int] = Field(
        default_factory=list,
        description="Pages likely excluded from the candidate boundary.",
    )
    start_evidence_id: str | None = Field(
        default=None,
        description="Evidence ID likely marking the candidate start.",
    )
    end_evidence_id: str | None = Field(
        default=None,
        description="Evidence ID likely marking the candidate end.",
    )
    rationale: str | None = Field(default=None, description="Reason for the boundary hint.")
    confidence: ConfidenceScore = Field(description="Confidence in this boundary hint.")

    @model_validator(mode="after")
    def validate_boundary_pages(self) -> "BoundaryHint":
        """Boundary pages must be internally consistent."""

        if (
            self.start_page is not None
            and self.end_page is not None
            and self.end_page < self.start_page
        ):
            raise ValueError("BoundaryHint end_page cannot be before start_page.")
        if len(self.included_pages) != len(set(self.included_pages)):
            raise ValueError("BoundaryHint included_pages cannot contain duplicates.")
        if len(self.excluded_pages) != len(set(self.excluded_pages)):
            raise ValueError("BoundaryHint excluded_pages cannot contain duplicates.")
        return self


class RejectionReason(ContractModel):
    """Structured reason a candidate or mention should not become an L4."""

    code: RejectionReasonCode = Field(description="Standard rejection reason category.")
    explanation: str = Field(description="Human-readable rejection rationale.")
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="Evidence IDs supporting the rejection reason.",
    )


class TraceabilitySummary(ContractModel):
    """Summary of source traceability coverage for candidate detection."""

    candidate_count: int = Field(ge=0, description="Total candidate, rejected, and mention count.")
    generatable_candidate_count: int = Field(
        ge=0,
        description="Number of candidates with should_generate_l4=true.",
    )
    rejected_candidate_count: int = Field(ge=0, description="Rejected candidate count.")
    non_l4_mention_count: int = Field(ge=0, description="Non-L4 mention count.")
    evidence_span_count: int = Field(ge=0, description="Total evidence span count.")
    pages_with_evidence_count: int = Field(ge=0, description="Count of pages with evidence.")
    image_evidence_count: int = Field(ge=0, description="Evidence spans referencing images.")
    table_evidence_count: int = Field(ge=0, description="Evidence spans referencing tables.")
    has_page_traceability: bool = Field(description="Whether page-level traceability exists.")
    has_visual_traceability: bool = Field(description="Whether visual evidence is referenced.")
    coverage_notes: list[str] = Field(default_factory=list, description="Traceability notes.")


class L4CandidateDetectionMetadata(ContractModel):
    """Metadata copied or summarized from the processed extraction bundle."""

    source_file_type: SourceFileType = Field(description="Source file type.")
    page_count: int = Field(ge=1, description="Total page count from extraction metadata.")
    processed_text_path: str | None = Field(
        default=None,
        description="Path to processed text within the extraction bundle.",
    )
    processed_images_dir: str | None = Field(
        default=None,
        description="Path to processed images within the extraction bundle.",
    )
    source_document_id: str | None = Field(
        default=None,
        description="Optional upstream source document identifier.",
    )
    source_schema_version: str | None = Field(
        default=None,
        description="Optional upstream extraction schema version.",
    )
    notes: list[str] = Field(default_factory=list, description="Metadata notes.")


class L4CandidateDetectionCandidate(ContractModel):
    """Candidate-level output from L4 candidate detection."""

    candidate_id: str = Field(description="Stable unique identifier within the document result.")
    candidate_title: str = Field(description="Human-readable proposed title or mention title.")
    process_name: str | None = Field(default=None, description="Business process or action name.")
    candidate_type: CandidateType = Field(description="Candidate category.")
    primary_t_code_or_app: SystemReference | None = Field(
        default=None,
        description="Primary T-code, SAP app, report, or system for this candidate.",
    )
    supporting_t_codes_or_apps: list[SystemReference] = Field(
        default_factory=list,
        description="Supporting or mention-only references.",
    )
    business_domain: str | None = Field(default=None, description="Business domain or function.")
    source_pages: list[int] = Field(
        default_factory=list,
        description="Source pages that support the candidate decision.",
    )
    evidence_spans: list[EvidenceSpan] = Field(
        default_factory=list,
        description="Evidence spans supporting the candidate decision.",
    )
    evidence_summary: str = Field(description="Short evidence-based candidate rationale.")
    procedural_strength: ConfidenceScore = Field(
        description="Confidence in the executable procedural evidence.",
    )
    confidence: ConfidenceScore = Field(description="Overall confidence in this candidate record.")
    should_generate_l4: bool = Field(
        description="Whether downstream planning/generation may proceed.",
    )
    generation_priority: GenerationPriority = Field(description="Generation priority.")
    downstream_boundary_hints: list[BoundaryHint] = Field(
        default_factory=list,
        description="Boundary hints for the downstream boundary-detection stage.",
    )
    missing_information: list[str] = Field(
        default_factory=list,
        description="Information missing before safe downstream L4 generation.",
    )
    review_flags: list[ReviewFlag] = Field(default_factory=list, description="Candidate flags.")
    rejection_reason: RejectionReason | None = Field(
        default=None,
        description="Structured rejection reason for rejected and non-L4 records.",
    )

    @model_validator(mode="after")
    def validate_candidate_contract(self) -> "L4CandidateDetectionCandidate":
        """Enforce candidate-level contract invariants without detecting candidates."""

        if len(self.source_pages) != len(set(self.source_pages)):
            raise ValueError("source_pages cannot contain duplicates.")

        evidence_ids = [evidence.evidence_id for evidence in self.evidence_spans]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("Candidate evidence_ids must be unique within a candidate.")

        if self.primary_t_code_or_app is not None:
            if self.primary_t_code_or_app.role != SystemReferenceRole.PRIMARY:
                raise ValueError("primary_t_code_or_app must have role='primary'.")

        if any(
            reference.role == SystemReferenceRole.PRIMARY
            for reference in self.supporting_t_codes_or_apps
        ):
            raise ValueError("supporting_t_codes_or_apps cannot contain role='primary'.")

        if self.candidate_type in {
            CandidateType.REJECTED_CANDIDATE,
            CandidateType.NON_L4_MENTION,
        }:
            if self.should_generate_l4:
                raise ValueError(
                    "Rejected or non-L4 candidates cannot set should_generate_l4=true."
                )
            if self.rejection_reason is None:
                raise ValueError("Rejected or non-L4 candidates require rejection_reason.")

        if self.should_generate_l4:
            if self.candidate_type != CandidateType.PRIMARY_L4_CANDIDATE:
                raise ValueError(
                    "Only primary_l4_candidate records can set should_generate_l4=true."
                )
            if not self.source_pages:
                raise ValueError("Generatable L4 candidates require source_pages.")
            if not self.evidence_spans:
                raise ValueError("Generatable L4 candidates require evidence_spans.")
            if self.generation_priority == GenerationPriority.NONE:
                raise ValueError("Generatable L4 candidates require a generation priority.")
            if self.procedural_strength.label in {
                ConfidenceLabel.LOW,
                ConfidenceLabel.VERY_LOW,
                ConfidenceLabel.UNKNOWN,
            }:
                raise ValueError(
                    "Generatable L4 candidates require sufficient procedural strength."
                )

        if not self.should_generate_l4 and self.generation_priority == GenerationPriority.HIGH:
            raise ValueError("Non-generatable candidates cannot have high generation priority.")

        if self.rejection_reason is not None:
            unknown_reason_ids = set(self.rejection_reason.evidence_ids) - set(evidence_ids)
            if unknown_reason_ids:
                raise ValueError("rejection_reason evidence_ids must exist in evidence_spans.")

        return self


class L4CandidateDetectionResult(ContractModel):
    """Top-level L4 candidate detection output contract."""

    schema_version: Literal["l4_candidate_detection.v1"] = Field(
        default="l4_candidate_detection.v1",
        description="L4 candidate detection schema version.",
    )
    status: OutputStatus = Field(description="Lifecycle status of this output artifact.")
    document_id: str = Field(description="Stable source document identifier.")
    source_file_name: str = Field(description="Original source file name.")
    document_role: DocumentRoleReference = Field(
        description="Document-role classification reference consumed by this contract.",
    )
    detected_candidates: list[L4CandidateDetectionCandidate] = Field(
        default_factory=list,
        description="Potential primary, supporting, reference, or compound candidates.",
    )
    rejected_candidates: list[L4CandidateDetectionCandidate] = Field(
        default_factory=list,
        description="Rejected candidates that should not proceed to L4 generation.",
    )
    non_l4_mentions: list[L4CandidateDetectionCandidate] = Field(
        default_factory=list,
        description="Mention-only references that are not L4 candidates.",
    )
    global_supporting_processes: list[SystemReference] = Field(
        default_factory=list,
        description="Document-level supporting references not owned by a single candidate.",
    )
    review_flags: list[ReviewFlag] = Field(default_factory=list, description="Result-level flags.")
    confidence_summary: ConfidenceScore = Field(description="Overall result confidence.")
    traceability_summary: TraceabilitySummary = Field(description="Traceability coverage summary.")
    metadata: L4CandidateDetectionMetadata = Field(description="Processed-bundle metadata.")

    @model_validator(mode="after")
    def validate_result_contract(self) -> "L4CandidateDetectionResult":
        """Enforce result-level uniqueness, bucket semantics, and traceability counts."""

        all_candidates = [
            *self.detected_candidates,
            *self.rejected_candidates,
            *self.non_l4_mentions,
        ]
        candidate_ids = [candidate.candidate_id for candidate in all_candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("Candidate IDs must be unique across the detection result.")

        if any(
            candidate.candidate_type
            in {CandidateType.REJECTED_CANDIDATE, CandidateType.NON_L4_MENTION}
            for candidate in self.detected_candidates
        ):
            raise ValueError("Detected candidates cannot contain rejected or non-L4 records.")

        if any(
            candidate.candidate_type != CandidateType.REJECTED_CANDIDATE
            for candidate in self.rejected_candidates
        ):
            raise ValueError("rejected_candidates can contain only rejected_candidate records.")

        if any(
            candidate.candidate_type != CandidateType.NON_L4_MENTION
            for candidate in self.non_l4_mentions
        ):
            raise ValueError("non_l4_mentions can contain only non_l4_mention candidates.")

        if any(
            reference.role == SystemReferenceRole.PRIMARY
            for reference in self.global_supporting_processes
        ):
            raise ValueError("global_supporting_processes cannot contain role='primary'.")

        self._validate_page_references(all_candidates)
        self._validate_traceability_summary(all_candidates)
        return self

    def _validate_page_references(
        self,
        all_candidates: list[L4CandidateDetectionCandidate],
    ) -> None:
        """Validate source and boundary pages against document page count."""

        pages: list[int] = []
        for candidate in all_candidates:
            pages.extend(candidate.source_pages)
            for evidence in candidate.evidence_spans:
                if evidence.page_number is not None:
                    pages.append(evidence.page_number)
            for hint in candidate.downstream_boundary_hints:
                if hint.start_page is not None:
                    pages.append(hint.start_page)
                if hint.end_page is not None:
                    pages.append(hint.end_page)
                pages.extend(hint.included_pages)
                pages.extend(hint.excluded_pages)

        if any(page < 1 or page > self.metadata.page_count for page in pages):
            raise ValueError("Candidate page references must be within metadata.page_count.")

    def _validate_traceability_summary(
        self,
        all_candidates: list[L4CandidateDetectionCandidate],
    ) -> None:
        """Validate traceability summary counts against candidate records."""

        evidence_spans = [
            evidence for candidate in all_candidates for evidence in candidate.evidence_spans
        ]
        evidence_pages = {
            evidence.page_number
            for evidence in evidence_spans
            if evidence.page_number is not None
        }
        image_evidence_count = sum(
            1 for evidence in evidence_spans if evidence.image_id or evidence.image_placeholder
        )
        table_evidence_count = sum(1 for evidence in evidence_spans if evidence.table_reference)

        expected_counts = {
            "candidate_count": len(all_candidates),
            "generatable_candidate_count": sum(
                1 for candidate in all_candidates if candidate.should_generate_l4
            ),
            "rejected_candidate_count": len(self.rejected_candidates),
            "non_l4_mention_count": len(self.non_l4_mentions),
            "evidence_span_count": len(evidence_spans),
            "pages_with_evidence_count": len(evidence_pages),
            "image_evidence_count": image_evidence_count,
            "table_evidence_count": table_evidence_count,
        }
        for field_name, expected_value in expected_counts.items():
            if getattr(self.traceability_summary, field_name) != expected_value:
                raise ValueError(
                    f"traceability_summary.{field_name} must equal {expected_value}."
                )


# Backward-compatible aliases for the earlier Phase 1 design names.
Confidence = ConfidenceScore
BoundaryHints = BoundaryHint
L4CandidateTraceabilitySummary = TraceabilitySummary
