"""Structured AI output models for normalized L4 generation."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..contracts.support_context_and_l4_generation_plan import SourceTraceability


class NormalizedL4AIModel(BaseModel):
    """Base model for internal structured AI outputs."""

    model_config = ConfigDict(extra="forbid")


class AISectionOutput(NormalizedL4AIModel):
    """Normalized prose for one generated section."""

    normalized_text: str = ""
    context_block_ids: list[str] = Field(default_factory=list)
    source_traceability: SourceTraceability = Field(default_factory=SourceTraceability)


class AIImagePlacement(NormalizedL4AIModel):
    """AI decision for placing one planned image in the L4 text."""

    image_id: str
    placeholder: str
    surrounding_instruction: str | None = None
    placement_rationale: str
    source_traceability: SourceTraceability = Field(default_factory=SourceTraceability)

    @model_validator(mode="after")
    def validate_placeholder(self) -> "AIImagePlacement":
        """Keep placeholders in the rendering form."""

        if not self.placeholder.startswith("{{") or not self.placeholder.endswith("}}"):
            raise ValueError("AIImagePlacement.placeholder must use {{image_id}} form.")
        return self


class AICoverageItem(NormalizedL4AIModel):
    """AI-declared coverage for a required source item."""

    source_reference_id: str
    status: str
    generated_content_reference: str | None = None
    explanation: str


class AIGeneratedClaim(NormalizedL4AIModel):
    """One substantive generated claim for groundedness checks."""

    claim_text: str
    generated_content_reference: str
    source_traceability: SourceTraceability = Field(default_factory=SourceTraceability)
    supported: bool
    support_rationale: str


class NormalizedL4AIOutput(NormalizedL4AIModel):
    """Structured content produced by the OpenAI generation or repair agent."""

    l4_title: str
    introduction_purpose: AISectionOutput
    sub_process_general_concepts: AISectionOutput
    exceptions_and_troubleshooting: AISectionOutput
    appendix: AISectionOutput
    l4_normalized_text: str
    l4_context_block_ids: list[str] = Field(default_factory=list)
    l4_source_traceability: SourceTraceability = Field(default_factory=SourceTraceability)
    image_placements: list[AIImagePlacement] = Field(default_factory=list)
    covered_context_block_ids: list[str] = Field(default_factory=list)
    covered_step_group_ids: list[str] = Field(default_factory=list)
    coverage_items: list[AICoverageItem] = Field(default_factory=list)
    generated_claims: list[AIGeneratedClaim] = Field(default_factory=list)
    warnings_or_uncertainties: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_references(self) -> "NormalizedL4AIOutput":
        """Ensure AI output does not duplicate coverage references."""

        image_ids = [item.image_id for item in self.image_placements]
        if len(image_ids) != len(set(image_ids)):
            raise ValueError("image_placements cannot duplicate image_id.")
        return self

