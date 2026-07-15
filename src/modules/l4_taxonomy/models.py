"""Pydantic contracts owned by the L4 taxonomy module.

These models describe planned module data. They contain no pipeline behavior and do not redefine
the unavailable upstream extraction payload schema.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .contracts.l4_candidate_detection import (
    BoundaryHint,
    BoundaryHints,
    CandidateType,
    Confidence,
    ConfidenceLabel,
    ConfidenceScore,
    DocumentRole,
    DocumentRoleReference,
    EvidenceSpan,
    EvidenceType,
    GenerationPriority,
    IssueSeverity,
    L4CandidateDetectionCandidate,
    L4CandidateDetectionMetadata,
    L4CandidateDetectionResult,
    L4CandidateTraceabilitySummary,
    OutputStatus,
    RejectionReason,
    ReviewFlag,
    ReviewFlagCode,
    SourceFileType,
    SystemReference,
    SystemReferenceRole,
    SystemReferenceType,
    TCodeReference,
    TraceabilitySummary,
)
from .contracts.l4_candidate_detection import (
    DecisionStatus as CandidateDetectionDecisionStatus,
)
from .contracts.normalized_l4_generation import (
    BlockedCandidateManifestEntry,
    CoverageItem,
    CoverageStatus,
    GeneratedL4ManifestEntry,
    GenerationStatus,
    ImageRegistryItem,
    L4DocumentStatus,
    L4InstructionalInformation,
    NormalizedL4Document,
    NormalizedL4GenerationManifest,
    NormalizedL4Metadata,
    NormalizedL4ReviewFlag,
    NormalizedL4ReviewFlagCode,
    NormalizedL4Traceability,
    NormalizedTextBlock,
    QualityValidation,
    SupportInformation,
    TableRegistryItem,
    TraceabilityReference,
    ValidationCheckResult,
    ValidationCheckStatus,
    ValidationFinding,
)
from .contracts.primary_support_boundary_detection import (
    BoundaryDiagnostics,
    BoundaryRangeType,
    BoundaryTraceabilitySummary,
    CandidateBoundaryResolution,
    CandidateResolutionStatus,
    PageAssignment,
    PageOwnershipType,
    PrimarySupportBoundaryMetadata,
    PrimarySupportBoundaryResult,
    ProcessRelationship,
    ProcessRelationshipRole,
    ResultResolutionStatus,
    SourceBoundaryRange,
    UpstreamArtifactReference,
)
from .contracts.support_context_and_l4_generation_plan import (
    CandidatePlanningStatus,
    CandidateSupportContext,
    ContextBlockRequirement,
    ExcludedContentItem,
    IntendedL4Usage,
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
from .contracts.support_context_and_l4_generation_plan import (
    L4GenerationPlan as SupportContextL4GenerationPlan,
)

DecisionStatus = Literal["completed", "ambiguous", "abstained"]

__all__ = [
    "BoundaryHint",
    "BoundaryHints",
    "CandidateType",
    "Confidence",
    "ConfidenceLabel",
    "ConfidenceScore",
    "CandidateDetectionDecisionStatus",
    "DocumentRole",
    "DocumentRoleReference",
    "EvidenceSpan",
    "EvidenceType",
    "GenerationPriority",
    "IssueSeverity",
    "L4CandidateDetectionCandidate",
    "L4CandidateDetectionMetadata",
    "L4CandidateDetectionResult",
    "L4CandidateTraceabilitySummary",
    "OutputStatus",
    "RejectionReason",
    "ReviewFlag",
    "ReviewFlagCode",
    "SourceFileType",
    "SystemReference",
    "SystemReferenceRole",
    "SystemReferenceType",
    "TCodeReference",
    "TraceabilitySummary",
    "BoundaryDiagnostics",
    "BoundaryRangeType",
    "BoundaryTraceabilitySummary",
    "CandidateBoundaryResolution",
    "CandidateResolutionStatus",
    "PageAssignment",
    "PageOwnershipType",
    "PrimarySupportBoundaryMetadata",
    "PrimarySupportBoundaryResult",
    "ProcessRelationship",
    "ProcessRelationshipRole",
    "ResultResolutionStatus",
    "SourceBoundaryRange",
    "UpstreamArtifactReference",
    "CandidatePlanningStatus",
    "CandidateSupportContext",
    "ContextBlockRequirement",
    "ExcludedContentItem",
    "IntendedL4Usage",
    "MissingInformationItem",
    "PlacementType",
    "PlanStatus",
    "PlannedImage",
    "PlannedSection",
    "PlannedSectionType",
    "PlannedStepGroup",
    "PlannedTable",
    "PlanningResultStatus",
    "PlanningTraceabilitySummary",
    "SharedContentUsage",
    "SharedContextRegistryItem",
    "SourceTraceability",
    "SupportContextAndL4PlanResult",
    "SupportContextBlock",
    "SupportContextL4GenerationPlan",
    "SupportContextPlanningDiagnostics",
    "SupportContextPlanningMetadata",
    "SupportContextType",
    "UpstreamPlanningArtifactReference",
    "BlockedCandidateManifestEntry",
    "CoverageItem",
    "CoverageStatus",
    "GeneratedL4ManifestEntry",
    "GenerationStatus",
    "ImageRegistryItem",
    "L4DocumentStatus",
    "L4InstructionalInformation",
    "NormalizedL4Document",
    "NormalizedL4GenerationManifest",
    "NormalizedL4Metadata",
    "NormalizedL4ReviewFlag",
    "NormalizedL4ReviewFlagCode",
    "NormalizedL4Traceability",
    "NormalizedTextBlock",
    "QualityValidation",
    "SupportInformation",
    "TableRegistryItem",
    "TraceabilityReference",
    "ValidationCheckResult",
    "ValidationCheckStatus",
    "ValidationFinding",
]


class ModuleModel(BaseModel):
    """Base configuration for internal L4 taxonomy contracts."""

    model_config = ConfigDict(extra="forbid")


class ExtractionBundleReference(ModuleModel):
    """File references for one frozen upstream extraction bundle."""

    processed_directory: Path
    text_path: Path
    payload_path: Path
    images_directory: Path
    source_document_id: str | None = None


class EvidenceReference(ModuleModel):
    """Reference to source evidence without prescribing the extraction schema."""

    page_number: int | None = Field(default=None, ge=1)
    text_excerpt: str | None = None
    image_name: str | None = None
    table_reference: str | None = None


class DocumentRoleResult(ModuleModel):
    """Planned output of document role classification."""

    source_document_id: str
    roles: list[str] = Field(default_factory=list)
    primary_role: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    status: DecisionStatus
    evidence: list[EvidenceReference] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class L4Candidate(ModuleModel):
    """A potential L4 job aid identified in a source document."""

    candidate_id: str
    source_document_id: str
    title: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence: list[EvidenceReference] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ProcessSeparationResult(ModuleModel):
    """Planned primary and supporting candidate grouping."""

    primary_candidate_ids: list[str] = Field(default_factory=list)
    supporting_candidate_ids: list[str] = Field(default_factory=list)
    status: DecisionStatus
    notes: list[str] = Field(default_factory=list)


class CandidateBoundary(ModuleModel):
    """Planned source boundary for one L4 candidate."""

    candidate_id: str
    start: EvidenceReference | None = None
    end: EvidenceReference | None = None
    included_evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    status: DecisionStatus


class SupportContextResult(ModuleModel):
    """Planned support-context classification for one candidate."""

    candidate_id: str
    context_type: str | None = None
    supports_candidate_ids: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    status: DecisionStatus
    evidence: list[EvidenceReference] = Field(default_factory=list)


class L4PlanStep(ModuleModel):
    """One planned step in an L4 job aid."""

    step_id: str
    title: str
    description: str | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list)


class L4GenerationPlan(ModuleModel):
    """Structured plan produced before L4 content generation."""

    candidate_id: str
    title: str
    objective: str | None = None
    audience: str | None = None
    steps: list[L4PlanStep] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class L4Section(ModuleModel):
    """One section of a generated L4 document."""

    section_id: str
    heading: str
    content: str


class GeneratedL4Document(ModuleModel):
    """Structured L4 content before DOCX rendering."""

    candidate_id: str
    title: str
    sections: list[L4Section] = Field(default_factory=list)


class TraceabilityRecord(ModuleModel):
    """Mapping from generated output to source evidence."""

    output_reference: str
    evidence: list[EvidenceReference] = Field(default_factory=list)


class ValidationIssue(ModuleModel):
    """One issue found while validating an L4 result."""

    severity: IssueSeverity
    message: str
    output_reference: str | None = None


class ValidationResult(ModuleModel):
    """Planned validation result for generated L4 content."""

    is_valid: bool
    issues: list[ValidationIssue] = Field(default_factory=list)
