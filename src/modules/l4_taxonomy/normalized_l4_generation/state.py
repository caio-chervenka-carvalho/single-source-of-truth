"""LangGraph state for normalized L4 generation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypedDict

from ..contracts.normalized_l4_generation import NormalizedL4Document, QualityValidation
from .ai_models import NormalizedL4AIOutput
from .inventory import CandidateGenerationPackage, GenerationInventory
from .validators import ParsedNormalizedL4GenerationInputs


class NormalizedL4GraphState(TypedDict, total=False):
    """Document-level graph state for normalized L4 generation."""

    generation_plan_artifact: Mapping[str, Any]
    generation_diagnostics_artifact: Mapping[str, Any]
    document_text: str
    payload: Mapping[str, Any]
    output_dir: str
    parsed_inputs: ParsedNormalizedL4GenerationInputs
    inventory: GenerationInventory
    generated_entries: list[Any]
    blocked_entries: list[Any]
    skipped_entries: list[Any]
    run_review_flags: list[Any]
    candidate_diagnostics: list[dict[str, Any]]
    final_manifest: Any


class CandidateGenerationState(TypedDict, total=False):
    """Candidate-level graph state for normalized L4 generation."""

    package: CandidateGenerationPackage
    ai_output: NormalizedL4AIOutput
    ai_error: str
    validation_findings: list[str]
    quality_validation: QualityValidation
    retry_count: int
    repair_count: int
    final_document: NormalizedL4Document
    blocked_reason: str
