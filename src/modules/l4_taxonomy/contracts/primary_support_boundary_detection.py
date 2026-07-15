"""Primary/supporting process separation and L4 boundary output contract."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .l4_candidate_detection import (
    CandidateType,
    ConfidenceLabel,
    ConfidenceScore,
    DocumentRoleReference,
    IssueSeverity,
    OutputStatus,
    ReviewFlag,
    ReviewFlagCode,
    SourceFileType,
    SystemReference,
    SystemReferenceType,
)


class BoundaryContractModel(BaseModel):
    """Base model for strict boundary-stage records."""

    model_config = ConfigDict(extra="forbid")


class ResultResolutionStatus(StrEnum):
    """Overall completion status for the combined module."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    REQUIRES_REVIEW = "requires_review"
    EMPTY = "empty"
    FAILED = "failed"


class CandidateResolutionStatus(StrEnum):
    """Candidate-level decision after primary/support and boundary analysis."""

    CONFIRMED = "confirmed"
    DOWNGRADED = "downgraded"
    MERGED = "merged"
    SPLIT = "split"
    REJECTED = "rejected"
    REQUIRES_REVIEW = "requires_review"


class ProcessRelationshipRole(StrEnum):
    """Role a process, transaction, application, or reference plays."""

    PRIMARY_PROCESS = "primary_process"
    SUPPORTING_PROCESS = "supporting_process"
    PREREQUISITE_PROCESS = "prerequisite_process"
    VALIDATION_PROCESS = "validation_process"
    INVESTIGATION_PROCESS = "investigation_process"
    NAVIGATION_REFERENCE = "navigation_reference"
    POST_PROCESS = "post_process"
    ALTERNATIVE_PROCESS = "alternative_process"
    SHARED_CONTEXT = "shared_context"
    UNRELATED_PROCESS = "unrelated_process"
    REJECTED_REFERENCE = "rejected_reference"


class BoundaryRangeType(StrEnum):
    """Semantic type of a boundary range."""

    CORE = "core"
    SUPPORT = "support"
    SHARED = "shared"
    EXCLUDED = "excluded"
    TRANSITION = "transition"
    UNRESOLVED = "unresolved"


class PageOwnershipType(StrEnum):
    """Global ownership type for one source page or source unit."""

    CANDIDATE_CORE = "candidate_core"
    CANDIDATE_SUPPORT = "candidate_support"
    SHARED_SUPPORT = "shared_support"
    TRANSITION = "transition"
    NOISE = "noise"
    UNRELATED = "unrelated"
    UNRESOLVED = "unresolved"


class UpstreamArtifactReference(BoundaryContractModel):
    """References to upstream artifacts consumed by this module."""

    classification_schema_version: str = Field(description="Source-role schema version.")
    candidate_schema_version: str = Field(description="Candidate-detection schema version.")
    diagnostics_module_version: str | None = Field(
        default=None,
        description="Upstream diagnostics module version, when available.",
    )
    classification_artifact_path: str | None = Field(default=None)
    candidate_artifact_path: str | None = Field(default=None)
    diagnostics_artifact_path: str | None = Field(default=None)
    input_fingerprint: str | None = Field(default=None)


class SourceBoundaryRange(BoundaryContractModel):
    """One source range or page set assigned to a candidate."""

    range_id: str = Field(description="Stable range identifier within this result.")
    range_type: BoundaryRangeType = Field(description="Semantic type of this range.")
    start_page: int | None = Field(default=None, ge=1)
    end_page: int | None = Field(default=None, ge=1)
    included_pages: list[int] = Field(default_factory=list)
    excluded_pages: list[int] = Field(default_factory=list)
    source_unit_ids: list[str] = Field(default_factory=list)
    text_span_ids: list[str] = Field(default_factory=list)
    image_ids: list[str] = Field(default_factory=list)
    image_placeholders: list[str] = Field(default_factory=list)
    table_ids: list[str] = Field(default_factory=list)
    transition_pages: list[int] = Field(default_factory=list)
    shared_pages: list[int] = Field(default_factory=list)
    overlap_pages: list[int] = Field(default_factory=list)
    support_only_pages: list[int] = Field(default_factory=list)
    unresolved_pages: list[int] = Field(default_factory=list)
    start_evidence_id: str | None = Field(default=None)
    end_evidence_id: str | None = Field(default=None)
    rationale: str = Field(description="Evidence-based boundary rationale.")
    confidence: ConfidenceScore = Field(description="Confidence in this boundary range.")
    review_flags: list[ReviewFlag] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_range_pages(self) -> "SourceBoundaryRange":
        """Ensure page lists and start/end values are internally consistent."""

        if (
            self.start_page is not None
            and self.end_page is not None
            and self.end_page < self.start_page
        ):
            raise ValueError("Boundary range end_page cannot be before start_page.")

        page_lists = {
            "included_pages": self.included_pages,
            "excluded_pages": self.excluded_pages,
            "transition_pages": self.transition_pages,
            "shared_pages": self.shared_pages,
            "overlap_pages": self.overlap_pages,
            "support_only_pages": self.support_only_pages,
            "unresolved_pages": self.unresolved_pages,
        }
        for field_name, pages in page_lists.items():
            if len(pages) != len(set(pages)):
                raise ValueError(f"{field_name} cannot contain duplicate pages.")

        if self.included_pages:
            if self.start_page is None:
                self.start_page = min(self.included_pages)
            if self.end_page is None:
                self.end_page = max(self.included_pages)

        if self.start_page is not None and self.end_page is not None and self.included_pages:
            out_of_range = [
                page
                for page in self.included_pages
                if page < self.start_page or page > self.end_page
            ]
            if out_of_range:
                raise ValueError("included_pages must fall within start_page/end_page.")

        return self


class ProcessRelationship(BoundaryContractModel):
    """Primary/supporting relationship between a reference and candidate(s)."""

    relationship_id: str = Field(description="Stable relationship identifier.")
    reference_name: str = Field(description="Process, transaction, app, report, or context name.")
    t_code_or_app: str | None = Field(default=None)
    reference_type: SystemReferenceType | None = Field(default=None)
    role: ProcessRelationshipRole = Field(description="Role assigned to this reference.")
    related_candidate_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    source_pages: list[int] = Field(default_factory=list)
    rationale: str = Field(description="Evidence-based relationship rationale.")
    confidence: ConfidenceScore = Field(description="Confidence in this relationship.")
    review_flags: list[ReviewFlag] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_relationship(self) -> "ProcessRelationship":
        """Ensure relationship pages are unique."""

        if len(self.related_candidate_ids) != len(set(self.related_candidate_ids)):
            raise ValueError("related_candidate_ids cannot contain duplicates.")
        if len(self.source_pages) != len(set(self.source_pages)):
            raise ValueError("relationship source_pages cannot contain duplicates.")
        return self


class CandidateBoundaryResolution(BoundaryContractModel):
    """Final candidate resolution after primary/support and boundary analysis."""

    candidate_id: str
    candidate_title: str
    upstream_candidate_type: CandidateType
    candidate_status: CandidateResolutionStatus
    should_generate_l4: bool
    primary_process: str | None = Field(default=None)
    primary_t_code_or_app: SystemReference | None = Field(default=None)
    supporting_relationship_ids: list[str] = Field(default_factory=list)
    final_boundaries: list[SourceBoundaryRange] = Field(default_factory=list)
    core_pages: list[int] = Field(default_factory=list)
    support_pages: list[int] = Field(default_factory=list)
    shared_pages: list[int] = Field(default_factory=list)
    excluded_pages: list[int] = Field(default_factory=list)
    transition_pages: list[int] = Field(default_factory=list)
    unresolved_pages: list[int] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: ConfidenceScore
    review_flags: list[ReviewFlag] = Field(default_factory=list)
    resolution_notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_candidate_resolution(self) -> "CandidateBoundaryResolution":
        """Ensure candidate status and boundary fields are compatible."""

        page_fields = {
            "core_pages": self.core_pages,
            "support_pages": self.support_pages,
            "shared_pages": self.shared_pages,
            "excluded_pages": self.excluded_pages,
            "transition_pages": self.transition_pages,
            "unresolved_pages": self.unresolved_pages,
        }
        for field_name, pages in page_fields.items():
            if len(pages) != len(set(pages)):
                raise ValueError(f"{field_name} cannot contain duplicate pages.")

        if self.candidate_status == CandidateResolutionStatus.CONFIRMED:
            if not self.primary_process:
                raise ValueError("confirmed candidates require primary_process.")
            if not self.core_pages and not any(
                boundary.range_type == BoundaryRangeType.CORE
                for boundary in self.final_boundaries
            ):
                raise ValueError("confirmed candidates require a core boundary.")
            if not self.should_generate_l4:
                raise ValueError("confirmed candidates must remain generatable.")

        if self.candidate_status in {
            CandidateResolutionStatus.REJECTED,
            CandidateResolutionStatus.REQUIRES_REVIEW,
            CandidateResolutionStatus.DOWNGRADED,
        }:
            if self.should_generate_l4:
                raise ValueError(
                    "rejected, downgraded, or review-required candidates cannot generate L4."
                )

        return self


class PageAssignment(BoundaryContractModel):
    """Global page/source-unit ownership assignment."""

    page_number: int = Field(ge=1)
    source_unit_id: str
    ownership_type: PageOwnershipType
    candidate_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    image_ids: list[str] = Field(default_factory=list)
    image_placeholders: list[str] = Field(default_factory=list)
    table_ids: list[str] = Field(default_factory=list)
    rationale: str
    confidence: ConfidenceScore
    review_flags: list[ReviewFlag] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_assignment(self) -> "PageAssignment":
        """Ensure ownership assignments do not hide duplicate candidate references."""

        if len(self.candidate_ids) != len(set(self.candidate_ids)):
            raise ValueError("PageAssignment candidate_ids cannot contain duplicates.")
        if self.ownership_type in {
            PageOwnershipType.CANDIDATE_CORE,
            PageOwnershipType.CANDIDATE_SUPPORT,
            PageOwnershipType.SHARED_SUPPORT,
            PageOwnershipType.TRANSITION,
        } and not self.candidate_ids:
            raise ValueError("Candidate-owned pages require candidate_ids.")
        return self


class BoundaryTraceabilitySummary(BoundaryContractModel):
    """Traceability coverage summary for boundary-stage output."""

    candidate_resolution_count: int = Field(ge=0)
    confirmed_candidate_count: int = Field(ge=0)
    review_required_candidate_count: int = Field(ge=0)
    rejected_candidate_count: int = Field(ge=0)
    relationship_count: int = Field(ge=0)
    page_assignment_count: int = Field(ge=0)
    unassigned_page_count: int = Field(ge=0)
    pages_with_candidate_ownership_count: int = Field(ge=0)
    overlap_page_count: int = Field(ge=0)
    transition_page_count: int = Field(ge=0)
    image_reference_count: int = Field(ge=0)
    table_reference_count: int = Field(ge=0)
    has_page_traceability: bool
    has_visual_traceability: bool
    coverage_notes: list[str] = Field(default_factory=list)


class PrimarySupportBoundaryMetadata(BoundaryContractModel):
    """Source and execution metadata for the combined module."""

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


class BoundaryDiagnostics(BoundaryContractModel):
    """Non-secret diagnostics preserved inside the strict result."""

    ai_attempted: bool
    validation_error_count: int = Field(default=0, ge=0)
    repair_attempt_count: int = Field(default=0, ge=0)
    fallback_reason: str | None = Field(default=None)
    analyzed_page_count: int = Field(ge=0)
    input_validation_notes: list[str] = Field(default_factory=list)
    reconciliation_notes: list[str] = Field(default_factory=list)


class PrimarySupportBoundaryResult(BoundaryContractModel):
    """Top-level combined primary/supporting and boundary-detection result."""

    schema_version: Literal["primary_support_boundary_detection.v1"] = Field(
        default="primary_support_boundary_detection.v1"
    )
    status: OutputStatus
    resolution_status: ResultResolutionStatus
    document_id: str
    source_file_name: str
    document_role: DocumentRoleReference
    upstream_artifacts: UpstreamArtifactReference
    candidate_resolutions: list[CandidateBoundaryResolution] = Field(default_factory=list)
    process_relationships: list[ProcessRelationship] = Field(default_factory=list)
    page_assignments: list[PageAssignment] = Field(default_factory=list)
    unassigned_pages: list[int] = Field(default_factory=list)
    global_review_flags: list[ReviewFlag] = Field(default_factory=list)
    confidence_summary: ConfidenceScore
    traceability_summary: BoundaryTraceabilitySummary
    metadata: PrimarySupportBoundaryMetadata
    diagnostics: BoundaryDiagnostics

    @model_validator(mode="after")
    def validate_result(self) -> "PrimarySupportBoundaryResult":
        """Enforce cross-record consistency for final boundary outputs."""

        self._validate_candidate_ids()
        self._validate_relationship_references()
        self._validate_pages()
        self._validate_traceability_summary()
        return self

    def _validate_candidate_ids(self) -> None:
        candidate_ids = [candidate.candidate_id for candidate in self.candidate_resolutions]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("candidate_resolutions candidate_id values must be unique.")

        known_candidate_ids = set(candidate_ids)
        for assignment in self.page_assignments:
            unknown_ids = set(assignment.candidate_ids) - known_candidate_ids
            if unknown_ids:
                raise ValueError(
                    "page assignment candidate_ids must exist in candidate_resolutions."
                )

        for relationship in self.process_relationships:
            unknown_ids = set(relationship.related_candidate_ids) - known_candidate_ids
            if unknown_ids:
                raise ValueError(
                    "process relationship related_candidate_ids must exist in "
                    "candidate_resolutions."
                )

    def _validate_relationship_references(self) -> None:
        relationship_ids = [
            relationship.relationship_id for relationship in self.process_relationships
        ]
        if len(relationship_ids) != len(set(relationship_ids)):
            raise ValueError("process_relationships relationship_id values must be unique.")
        known_relationship_ids = set(relationship_ids)
        for candidate in self.candidate_resolutions:
            unknown_ids = set(candidate.supporting_relationship_ids) - known_relationship_ids
            if unknown_ids:
                raise ValueError(
                    "candidate supporting_relationship_ids must exist in process_relationships."
                )

    def _validate_pages(self) -> None:
        page_count = self.metadata.page_count
        page_fields: list[int] = [*self.unassigned_pages]
        for assignment in self.page_assignments:
            page_fields.append(assignment.page_number)
        for relationship in self.process_relationships:
            page_fields.extend(relationship.source_pages)
        for candidate in self.candidate_resolutions:
            page_fields.extend(candidate.core_pages)
            page_fields.extend(candidate.support_pages)
            page_fields.extend(candidate.shared_pages)
            page_fields.extend(candidate.excluded_pages)
            page_fields.extend(candidate.transition_pages)
            page_fields.extend(candidate.unresolved_pages)
            for boundary in candidate.final_boundaries:
                if boundary.start_page is not None:
                    page_fields.append(boundary.start_page)
                if boundary.end_page is not None:
                    page_fields.append(boundary.end_page)
                page_fields.extend(boundary.included_pages)
                page_fields.extend(boundary.excluded_pages)
                page_fields.extend(boundary.transition_pages)
                page_fields.extend(boundary.shared_pages)
                page_fields.extend(boundary.overlap_pages)
                page_fields.extend(boundary.support_only_pages)
                page_fields.extend(boundary.unresolved_pages)

        if any(page < 1 or page > page_count for page in page_fields):
            raise ValueError("All page references must fall within metadata.page_count.")

        assignment_pages = {assignment.page_number for assignment in self.page_assignments}
        unassigned = set(self.unassigned_pages)
        if assignment_pages & unassigned:
            raise ValueError("unassigned_pages cannot also appear in page_assignments.")

        accounted_pages = assignment_pages | unassigned
        expected_pages = set(range(1, page_count + 1))
        if accounted_pages != expected_pages:
            raise ValueError("Every page must appear in page_assignments or unassigned_pages.")

        page_candidate_map: dict[int, set[str]] = {}
        page_types: dict[int, set[PageOwnershipType]] = {}
        for assignment in self.page_assignments:
            page_candidate_map.setdefault(assignment.page_number, set()).update(
                assignment.candidate_ids
            )
            page_types.setdefault(assignment.page_number, set()).add(assignment.ownership_type)

        explicit_overlap_types = {
            PageOwnershipType.TRANSITION,
            PageOwnershipType.SHARED_SUPPORT,
            PageOwnershipType.UNRESOLVED,
        }
        for page, candidate_ids in page_candidate_map.items():
            if len(candidate_ids) > 1 and not (page_types[page] & explicit_overlap_types):
                raise ValueError(
                    "Pages assigned to multiple candidates must be marked transition, "
                    "shared_support, or unresolved."
                )

    def _validate_traceability_summary(self) -> None:
        confirmed = sum(
            1
            for candidate in self.candidate_resolutions
            if candidate.candidate_status == CandidateResolutionStatus.CONFIRMED
        )
        review_required = sum(
            1
            for candidate in self.candidate_resolutions
            if candidate.candidate_status == CandidateResolutionStatus.REQUIRES_REVIEW
        )
        rejected = sum(
            1
            for candidate in self.candidate_resolutions
            if candidate.candidate_status == CandidateResolutionStatus.REJECTED
        )
        candidate_owned_pages = {
            assignment.page_number
            for assignment in self.page_assignments
            if assignment.candidate_ids
        }
        overlap_pages = {
            assignment.page_number
            for assignment in self.page_assignments
            if len(assignment.candidate_ids) > 1
        }
        transition_pages = {
            assignment.page_number
            for assignment in self.page_assignments
            if assignment.ownership_type == PageOwnershipType.TRANSITION
        }
        image_ids = {
            image_id for assignment in self.page_assignments for image_id in assignment.image_ids
        }
        table_ids = {
            table_id for assignment in self.page_assignments for table_id in assignment.table_ids
        }
        expected = {
            "candidate_resolution_count": len(self.candidate_resolutions),
            "confirmed_candidate_count": confirmed,
            "review_required_candidate_count": review_required,
            "rejected_candidate_count": rejected,
            "relationship_count": len(self.process_relationships),
            "page_assignment_count": len(self.page_assignments),
            "unassigned_page_count": len(self.unassigned_pages),
            "pages_with_candidate_ownership_count": len(candidate_owned_pages),
            "overlap_page_count": len(overlap_pages),
            "transition_page_count": len(transition_pages),
            "image_reference_count": len(image_ids),
            "table_reference_count": len(table_ids),
        }
        for field_name, expected_value in expected.items():
            if getattr(self.traceability_summary, field_name) != expected_value:
                raise ValueError(f"traceability_summary.{field_name} must equal {expected_value}.")

        if self.traceability_summary.has_page_traceability != bool(self.page_assignments):
            raise ValueError("traceability_summary.has_page_traceability is inconsistent.")
        if self.traceability_summary.has_visual_traceability != bool(image_ids):
            raise ValueError("traceability_summary.has_visual_traceability is inconsistent.")


def review_flag(
    code: ReviewFlagCode,
    message: str,
    *,
    severity: IssueSeverity = IssueSeverity.WARNING,
    evidence_ids: list[str] | None = None,
) -> ReviewFlag:
    """Create a standard review flag for boundary-stage helpers."""

    return ReviewFlag(
        code=code,
        severity=severity,
        message=message,
        evidence_ids=evidence_ids or [],
    )


def confidence(
    score: float | None,
    label: ConfidenceLabel,
    rationale: str,
) -> ConfidenceScore:
    """Create a standard confidence object for boundary-stage helpers."""

    return ConfidenceScore(score=score, label=label, rationale=rationale)
