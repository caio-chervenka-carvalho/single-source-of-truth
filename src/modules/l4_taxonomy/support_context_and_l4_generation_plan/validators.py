"""Input and output validators for support-context and L4 planning."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..contracts.primary_support_boundary_detection import (
    CandidateResolutionStatus,
    PrimarySupportBoundaryResult,
)
from ..contracts.support_context_and_l4_generation_plan import (
    PlanStatus,
    SupportContextAndL4PlanResult,
)
from .exceptions import (
    SupportContextPlanningInputError,
    SupportContextPlanningValidationError,
)
from .inventory import PlanningDocumentInventory


class ParsedPlanningInputs(BaseModel):
    """Validated upstream inputs for the planning module."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    boundaries: PrimarySupportBoundaryResult
    diagnostics: dict[str, Any]
    page_count: int = Field(ge=1)
    diagnostics_input_fingerprint: str | None = None


def validate_support_context_planning_inputs(
    *,
    boundary_artifact: Mapping[str, Any],
    boundary_diagnostics_artifact: Mapping[str, Any],
    document_text: str,
    payload: Mapping[str, Any],
) -> ParsedPlanningInputs:
    """Validate runtime inputs before AI or deterministic planning."""

    if not isinstance(boundary_artifact, Mapping) or not boundary_artifact:
        raise SupportContextPlanningInputError("boundary_artifact is required.")
    if boundary_artifact.get("schema_version") != "primary_support_boundary_detection.v1":
        raise SupportContextPlanningInputError(
            "boundary_artifact must use primary_support_boundary_detection.v1."
        )
    if not isinstance(boundary_diagnostics_artifact, Mapping) or not boundary_diagnostics_artifact:
        raise SupportContextPlanningInputError("boundary_diagnostics_artifact is required.")
    if not isinstance(document_text, str):
        raise SupportContextPlanningInputError("document_text must be a string.")
    if not document_text.strip():
        raise SupportContextPlanningInputError("document_text cannot be empty.")
    if not isinstance(payload, Mapping) or not payload:
        raise SupportContextPlanningInputError("payload must be a non-empty mapping.")

    try:
        boundaries = PrimarySupportBoundaryResult.model_validate(boundary_artifact)
    except ValidationError as exc:
        raise SupportContextPlanningInputError(
            "boundary_artifact does not match the approved boundary contract."
        ) from exc

    errors: list[str] = []
    _validate_diagnostics_consistency(boundaries, boundary_diagnostics_artifact, errors)
    _validate_payload_consistency(boundaries, payload, errors)

    page_count = _payload_int(payload, "page_count") or boundaries.metadata.page_count
    if page_count < 1:
        errors.append("A valid positive page_count is required.")
    marker_count = document_text.count("--- PAGE ")
    if marker_count and marker_count > page_count:
        errors.append("document_text contains more page markers than payload page_count.")

    if errors:
        raise SupportContextPlanningInputError("; ".join(errors))

    return ParsedPlanningInputs(
        boundaries=boundaries,
        diagnostics=dict(boundary_diagnostics_artifact),
        page_count=page_count,
        diagnostics_input_fingerprint=_diagnostics_str(
            boundary_diagnostics_artifact,
            "input_fingerprint",
        ),
    )


def validate_support_context_planning_result(
    *,
    result: SupportContextAndL4PlanResult,
    inputs: ParsedPlanningInputs,
    inventory: PlanningDocumentInventory,
) -> None:
    """Validate module output against upstream input and deterministic inventory."""

    errors: list[str] = []
    boundaries = inputs.boundaries

    if result.document_id != boundaries.document_id:
        errors.append("result document_id must match boundary artifact.")
    if result.source_file_name != boundaries.source_file_name:
        errors.append("result source_file_name must match boundary artifact.")
    if result.document_role.primary_role != boundaries.document_role.primary_role:
        errors.append("result document_role must match boundary artifact.")
    if result.metadata.page_count != inventory.page_count:
        errors.append("result metadata.page_count must match deterministic inventory.")

    upstream_candidate_ids = {
        candidate.candidate_id for candidate in boundaries.candidate_resolutions
    }
    result_candidate_ids = {context.candidate_id for context in result.candidate_contexts}
    unknown_candidate_ids = result_candidate_ids - upstream_candidate_ids
    if unknown_candidate_ids:
        errors.append("result cannot introduce unknown candidate IDs.")

    rejected_candidate_ids = {
        candidate.candidate_id
        for candidate in boundaries.candidate_resolutions
        if candidate.candidate_status == CandidateResolutionStatus.REJECTED
    }
    for plan in result.generation_plans:
        if plan.candidate_id in rejected_candidate_ids:
            errors.append("rejected upstream candidates cannot receive generation plans.")
        if plan.plan_status == PlanStatus.READY_FOR_GENERATION and not plan.procedure_outline:
            errors.append("ready_for_generation plans require procedure outline.")

    known_source_units = set(inventory.source_unit_ids)
    known_image_ids = set(inventory.image_ids)
    known_table_ids = set(inventory.table_ids)
    known_pages = set(range(1, inventory.page_count + 1))
    for context in result.candidate_contexts:
        for block in context.context_blocks:
            if set(block.traceability.source_pages) - known_pages:
                errors.append("context block source pages must exist in source inventory.")
            if set(block.traceability.source_unit_ids) - known_source_units:
                errors.append("context block source_unit_ids must exist in source inventory.")
            if set(block.traceability.image_ids) - known_image_ids:
                errors.append("context block image_ids must exist in payload image inventory.")
            if set(block.traceability.table_ids) - known_table_ids:
                errors.append("context block table_ids must exist in source table inventory.")

    for plan in result.generation_plans:
        section_ids = {section.section_id for section in plan.section_sequence}
        step_ids = {step.step_group_id for step in plan.procedure_outline}
        for image in plan.images_to_include:
            if image.image_id not in known_image_ids:
                errors.append("planned image_ids must exist in payload image inventory.")
            if image.include and image.target_section_id:
                if image.target_section_id not in section_ids:
                    errors.append("planned image target_section_id must exist in plan sections.")
            if image.include and image.target_step_group_id:
                if image.target_step_group_id not in step_ids:
                    errors.append("planned image target_step_group_id must exist in plan steps.")
        for table in plan.tables_to_include:
            if table.table_id not in known_table_ids:
                errors.append("planned table_ids must exist in source table inventory.")
            if table.include and table.target_section_id:
                if table.target_section_id not in section_ids:
                    errors.append("planned table target_section_id must exist in plan sections.")
            if table.include and table.target_step_group_id:
                if table.target_step_group_id not in step_ids:
                    errors.append("planned table target_step_group_id must exist in plan steps.")

    if errors:
        raise SupportContextPlanningValidationError("; ".join(sorted(set(errors))))


def _validate_diagnostics_consistency(
    boundaries: PrimarySupportBoundaryResult,
    diagnostics: Mapping[str, Any],
    errors: list[str],
) -> None:
    if _diagnostics_str(diagnostics, "schema_version") != boundaries.schema_version:
        errors.append("diagnostics schema_version must match boundary artifact schema_version.")
    if _diagnostics_str(diagnostics, "document_id") != boundaries.document_id:
        errors.append("diagnostics document_id must match boundary artifact.")
    if _diagnostics_str(diagnostics, "source_file_name") != boundaries.source_file_name:
        errors.append("diagnostics source_file_name must match boundary artifact.")
    if _diagnostics_str(diagnostics, "module_version") != "primary_support_boundary_detection.v1":
        errors.append("diagnostics module_version must be primary_support_boundary_detection.v1.")


def _validate_payload_consistency(
    boundaries: PrimarySupportBoundaryResult,
    payload: Mapping[str, Any],
    errors: list[str],
) -> None:
    payload_document_id = _payload_str(payload, "document_id")
    if payload_document_id and payload_document_id != boundaries.document_id:
        errors.append("payload document_id does not match boundary artifact.")
    payload_source_name = _payload_str(payload, "source_file_name")
    if payload_source_name and payload_source_name != boundaries.source_file_name:
        errors.append("payload source_file_name does not match boundary artifact.")
    payload_page_count = _payload_int(payload, "page_count")
    if payload_page_count and payload_page_count != boundaries.metadata.page_count:
        errors.append("payload page_count does not match boundary artifact.")


def _payload_str(payload: Mapping[str, Any], key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) and value else None


def _payload_int(payload: Mapping[str, Any], key: str) -> int | None:
    value = payload.get(key)
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and value.isdigit():
        parsed = int(value)
        return parsed if parsed > 0 else None
    return None


def _diagnostics_str(diagnostics: Mapping[str, Any], key: str) -> str | None:
    value = diagnostics.get(key)
    return value if isinstance(value, str) and value else None
