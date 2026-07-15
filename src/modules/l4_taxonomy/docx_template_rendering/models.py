"""Pydantic models for DOCX template rendering artifacts."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DocxTemplateRenderingModel(BaseModel):
    """Base model for strict DOCX rendering artifacts."""

    model_config = ConfigDict(extra="forbid")


class RenderingStatus(StrEnum):
    """Overall status for one DOCX rendering run."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class DocumentValidationStatus(StrEnum):
    """Validation status for one generated DOCX document."""

    PASSED = "passed"
    FAILED = "failed"


class RenderSmokeStatus(StrEnum):
    """Temporary render-smoke status for one DOCX document."""

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class GeneratedDocxDocument(DocxTemplateRenderingModel):
    """Manifest entry for one attempted DOCX document output."""

    input_json_path: str | None = None
    l4_document_id: str | None = None
    candidate_id: str | None = None
    l4_title: str | None = None
    output_docx_path: str | None = None
    rendered_page_count: int | None = Field(default=None, ge=0)
    validation_status: DocumentValidationStatus
    render_smoke_status: RenderSmokeStatus = RenderSmokeStatus.SKIPPED
    failure_document: bool = False
    failure_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_output_presence(self) -> GeneratedDocxDocument:
        """Successful entries must point to an output DOCX."""

        if self.validation_status == DocumentValidationStatus.PASSED and not self.output_docx_path:
            raise ValueError("Passed DOCX entries require output_docx_path.")
        return self


class DocxTemplateRenderingManifest(DocxTemplateRenderingModel):
    """Manifest returned by the public DOCX text-rendering API."""

    schema_version: Literal["docx_template_rendering_manifest.v1"] = Field(
        default="docx_template_rendering_manifest.v1"
    )
    run_id: str
    source_artifact_dir: str
    template_path: str
    output_dir: str
    rendering_status: RenderingStatus
    normalized_l4_input_count: int = Field(ge=0)
    generated_docx_count: int = Field(ge=0)
    failure_docx_generated: bool
    generated_documents: list[GeneratedDocxDocument] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    diagnostics_path: str | None = None
    manifest_path: str | None = None
    upstream_manifest_path: str | None = None
    upstream_diagnostics_path: str | None = None
    temporary_render_root: str | None = None

    @model_validator(mode="after")
    def validate_counts(self) -> DocxTemplateRenderingManifest:
        """Keep manifest counts aligned with document entries."""

        passed_count = sum(
            1
            for document in self.generated_documents
            if document.validation_status == DocumentValidationStatus.PASSED
        )
        if self.generated_docx_count != passed_count:
            raise ValueError("generated_docx_count must equal passed generated document count.")
        failure_count = sum(1 for document in self.generated_documents if document.failure_document)
        if self.failure_docx_generated != bool(failure_count):
            raise ValueError("failure_docx_generated must reflect failure document entries.")
        return self
