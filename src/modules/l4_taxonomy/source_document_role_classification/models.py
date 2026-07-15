"""Contracts for source document role classification."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..contracts.l4_candidate_detection import (
    ConfidenceLabel,
    ConfidenceScore,
    DecisionStatus,
    DocumentRole,
    DocumentRoleReference,
    EvidenceSpan,
    OutputStatus,
    ReviewFlag,
    ReviewFlagCode,
    SourceFileType,
)


class SourceDocumentRoleModel(BaseModel):
    """Base model for strict source document role records."""

    model_config = ConfigDict(extra="forbid")


class EstimatedL4Cardinality(StrEnum):
    """Document-level estimate of downstream L4 cardinality."""

    ZERO = "zero"
    ONE = "one"
    MULTIPLE = "multiple"
    UNKNOWN = "unknown"


class RoleSignalCategory(StrEnum):
    """Categories of evidence used for whole-document role classification."""

    PROCEDURAL_DENSITY = "procedural_density"
    OPERATIONAL_ACTIONS = "operational_actions"
    SYSTEM_REFERENCES = "system_references"
    NUMBERED_INSTRUCTIONS = "numbered_instructions"
    SCREENSHOTS = "screenshots"
    TRAINING_INDICATORS = "training_indicators"
    WORKSHOP_INDICATORS = "workshop_indicators"
    CONCEPTUAL_DENSITY = "conceptual_density"
    PROCEDURAL_COMPLETENESS = "procedural_completeness"
    SOURCE_QUALITY = "source_quality"
    L4_CARDINALITY = "l4_cardinality"


class RoleSignal(SourceDocumentRoleModel):
    """One deterministic or AI-confirmed signal supporting the role decision."""

    category: RoleSignalCategory = Field(description="Business signal category.")
    name: str = Field(description="Stable signal name.")
    present: bool = Field(description="Whether the signal was found.")
    count: int | None = Field(default=None, ge=0, description="Optional raw signal count.")
    score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional normalized signal score.",
    )
    rationale: str = Field(description="Short explanation of how this signal affected the result.")
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="Evidence IDs supporting this signal.",
    )


class DeterministicDocumentSignals(SourceDocumentRoleModel):
    """Calculated non-AI features used as model input and fallback evidence."""

    document_id: str
    source_file_name: str
    source_file_type: SourceFileType
    page_count: int | None = Field(default=None, ge=1)
    page_marker_count: int = Field(ge=0)
    text_length: int = Field(ge=0)
    line_count: int = Field(ge=0)
    image_block_count: int = Field(ge=0)
    payload_image_count: int = Field(ge=0)
    screenshot_image_count: int = Field(ge=0)
    numbered_step_count: int = Field(ge=0)
    bullet_count: int = Field(ge=0)
    procedural_verb_count: int = Field(ge=0)
    job_aid_indicator_count: int = Field(ge=0)
    training_indicator_count: int = Field(ge=0)
    workshop_indicator_count: int = Field(ge=0)
    conceptual_indicator_count: int = Field(ge=0)
    action_phrase_count: int = Field(ge=0)
    unique_system_references: list[str] = Field(default_factory=list)
    system_reference_mention_count: int = Field(ge=0)
    repeated_procedure_heading_count: int = Field(ge=0)
    missing_page_markers: bool
    malformed_payload: bool
    unsupported_file_type: bool


class LLMRoleClassification(SourceDocumentRoleModel):
    """Strict structured output requested from the LLM."""

    primary_role: DocumentRole = Field(description="Best whole-document role.")
    roles: list[DocumentRole] = Field(
        default_factory=list,
        description="All applicable document roles, including the primary role.",
    )
    estimated_l4_cardinality: EstimatedL4Cardinality = Field(
        description="Document-level estimate of how many L4s the source could support.",
    )
    confidence: ConfidenceScore = Field(description="Model confidence in the role decision.")
    evidence_summary: str = Field(description="Concise evidence-based rationale.")
    review_flag_codes: list[ReviewFlagCode] = Field(
        default_factory=list,
        description="Review flag codes that should be raised, when applicable.",
    )

    @model_validator(mode="after")
    def ensure_primary_role_is_listed(self) -> "LLMRoleClassification":
        """Ensure roles includes the primary role for downstream consumers."""

        if self.primary_role not in self.roles:
            self.roles.insert(0, self.primary_role)
        return self


class SourceDocumentRoleClassificationMetadata(SourceDocumentRoleModel):
    """Metadata copied from the extraction bundle and local classifier execution."""

    source_file_type: SourceFileType = Field(description="Source file type.")
    page_count: int | None = Field(default=None, ge=1, description="Total page count, if known.")
    processed_text_path: str | None = Field(default=None)
    processed_images_dir: str | None = Field(default=None)
    source_document_id: str | None = Field(default=None)
    source_schema_version: str | None = Field(default=None)
    used_ai: bool = Field(description="Whether an AI classifier produced the accepted decision.")
    fallback_used: bool = Field(description="Whether deterministic fallback was used.")
    ai_model_name: str | None = Field(default=None, description="Non-secret AI model name.")
    retry_count: int = Field(default=0, ge=0, description="AI retry or repair attempts.")
    notes: list[str] = Field(default_factory=list)


class SourceDocumentRoleClassificationResult(SourceDocumentRoleModel):
    """Top-level output for source document role classification."""

    schema_version: Literal["source_document_role_classification.v1"] = Field(
        default="source_document_role_classification.v1",
        description="Source document role classification schema version.",
    )
    status: OutputStatus = Field(description="Lifecycle status of this output artifact.")
    document_id: str = Field(description="Stable source document identifier.")
    source_file_name: str = Field(description="Original source file name.")
    document_role: DocumentRoleReference = Field(
        description="Whole-document role classification reference.",
    )
    confidence: ConfidenceScore = Field(description="Overall classification confidence.")
    classification_evidence: list[EvidenceSpan] = Field(
        default_factory=list,
        description="Traceable source evidence supporting the document-role decision.",
    )
    role_signals: list[RoleSignal] = Field(
        default_factory=list,
        description="Structured deterministic and AI-confirmed role signals.",
    )
    estimated_l4_cardinality: EstimatedL4Cardinality = Field(
        description="Document-level estimate only; does not contain actual candidates.",
    )
    review_flags: list[ReviewFlag] = Field(default_factory=list)
    metadata: SourceDocumentRoleClassificationMetadata = Field(
        description="Source and classifier metadata.",
    )

    @model_validator(mode="after")
    def validate_evidence_references(self) -> "SourceDocumentRoleClassificationResult":
        """Ensure role, signal, and review flag evidence references point to known evidence."""

        evidence_ids = {evidence.evidence_id for evidence in self.classification_evidence}

        unknown_role_ids = set(self.document_role.evidence_ids) - evidence_ids
        if unknown_role_ids:
            raise ValueError("document_role evidence_ids must exist in classification_evidence.")

        for signal in self.role_signals:
            unknown_signal_ids = set(signal.evidence_ids) - evidence_ids
            if unknown_signal_ids:
                raise ValueError("role_signal evidence_ids must exist in classification_evidence.")

        for flag in self.review_flags:
            unknown_flag_ids = set(flag.evidence_ids) - evidence_ids
            if unknown_flag_ids:
                raise ValueError("review_flag evidence_ids must exist in classification_evidence.")

        if self.document_role.primary_role == DocumentRole.UNKNOWN:
            if self.confidence.label not in {
                ConfidenceLabel.LOW,
                ConfidenceLabel.VERY_LOW,
                ConfidenceLabel.UNKNOWN,
            }:
                raise ValueError("unknown document role requires low or unknown confidence.")

        if self.document_role.status == DecisionStatus.COMPLETED:
            if self.document_role.primary_role == DocumentRole.UNKNOWN:
                raise ValueError("completed decisions cannot have unknown primary_role.")

        return self
