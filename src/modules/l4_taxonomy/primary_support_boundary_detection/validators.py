"""Input and output validators for primary/support boundary detection."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..contracts.l4_candidate_detection import L4CandidateDetectionResult
from ..contracts.primary_support_boundary_detection import PrimarySupportBoundaryResult
from ..source_document_role_classification.models import SourceDocumentRoleClassificationResult
from .exceptions import (
    PrimarySupportBoundaryInputError,
    PrimarySupportBoundaryValidationError,
)
from .inventory import DocumentInventory


class ParsedBoundaryInputs(BaseModel):
    """Validated upstream inputs for the combined boundary module."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    classification: SourceDocumentRoleClassificationResult
    candidates: L4CandidateDetectionResult
    diagnostics: dict[str, Any]
    page_count: int = Field(ge=1)
    candidate_input_fingerprint: str | None = None
    diagnostics_input_fingerprint: str | None = None


def validate_primary_support_boundary_inputs(
    *,
    classification_artifact: Mapping[str, Any],
    candidate_artifact: Mapping[str, Any],
    diagnostics_artifact: Mapping[str, Any],
    document_text: str,
    payload: Mapping[str, Any],
) -> ParsedBoundaryInputs:
    """Validate runtime inputs before invoking AI or reconciliation."""

    if not isinstance(classification_artifact, Mapping) or not classification_artifact:
        raise PrimarySupportBoundaryInputError("classification_artifact is required.")
    if classification_artifact.get("schema_version") != "source_document_role_classification.v1":
        raise PrimarySupportBoundaryInputError(
            "classification_artifact must use source_document_role_classification.v1."
        )
    if not isinstance(candidate_artifact, Mapping) or not candidate_artifact:
        raise PrimarySupportBoundaryInputError("candidate_artifact is required.")
    if candidate_artifact.get("schema_version") != "l4_candidate_detection.v1":
        raise PrimarySupportBoundaryInputError(
            "candidate_artifact must use l4_candidate_detection.v1."
        )
    if not isinstance(diagnostics_artifact, Mapping) or not diagnostics_artifact:
        raise PrimarySupportBoundaryInputError("diagnostics_artifact is required.")
    if not isinstance(document_text, str):
        raise PrimarySupportBoundaryInputError("document_text must be a string.")
    if not document_text.strip():
        raise PrimarySupportBoundaryInputError("document_text cannot be empty.")
    if not isinstance(payload, Mapping) or not payload:
        raise PrimarySupportBoundaryInputError("payload must be a non-empty mapping.")

    try:
        classification = SourceDocumentRoleClassificationResult.model_validate(
            classification_artifact
        )
    except ValidationError as exc:
        raise PrimarySupportBoundaryInputError(
            "classification_artifact does not match the approved source-role contract."
        ) from exc

    try:
        candidates = L4CandidateDetectionResult.model_validate(candidate_artifact)
    except ValidationError as exc:
        raise PrimarySupportBoundaryInputError(
            "candidate_artifact does not match the approved candidate-detection contract."
        ) from exc

    errors: list[str] = []
    _validate_artifact_consistency(classification, candidates, errors)
    _validate_payload_consistency(classification, candidates, payload, errors)
    _validate_diagnostics_consistency(candidates, diagnostics_artifact, errors)
    _validate_candidate_evidence_references(candidates, errors)

    page_count = _payload_int(payload, "page_count") or candidates.metadata.page_count
    if page_count < 1:
        errors.append("A valid positive page_count is required.")
    marker_count = document_text.count("--- PAGE ")
    if marker_count and marker_count > page_count:
        errors.append("document_text contains more page markers than payload page_count.")

    candidate_fingerprint = _candidate_input_fingerprint(candidates)
    diagnostics_fingerprint = _diagnostics_str(diagnostics_artifact, "input_fingerprint")
    if candidate_fingerprint and diagnostics_fingerprint:
        if candidate_fingerprint != diagnostics_fingerprint:
            errors.append("candidate metadata input_fingerprint differs from diagnostics.")

    if errors:
        raise PrimarySupportBoundaryInputError("; ".join(errors))

    return ParsedBoundaryInputs(
        classification=classification,
        candidates=candidates,
        diagnostics=dict(diagnostics_artifact),
        page_count=page_count,
        candidate_input_fingerprint=candidate_fingerprint,
        diagnostics_input_fingerprint=diagnostics_fingerprint,
    )


def validate_primary_support_boundary_result(
    *,
    result: PrimarySupportBoundaryResult,
    inputs: ParsedBoundaryInputs,
    inventory: DocumentInventory,
) -> None:
    """Validate module output against upstream input and deterministic inventory."""

    errors: list[str] = []
    classification = inputs.classification
    candidates = inputs.candidates

    if result.document_id != classification.document_id:
        errors.append("result document_id must match classification artifact.")
    if result.document_id != candidates.document_id:
        errors.append("result document_id must match candidate artifact.")
    if result.source_file_name != classification.source_file_name:
        errors.append("result source_file_name must match classification artifact.")
    if result.source_file_name != candidates.source_file_name:
        errors.append("result source_file_name must match candidate artifact.")
    if result.document_role.primary_role != classification.document_role.primary_role:
        errors.append("result document_role must match classification artifact.")
    if result.metadata.page_count != inventory.page_count:
        errors.append("result metadata.page_count must match deterministic inventory.")

    upstream_candidate_ids = {
        candidate.candidate_id
        for candidate in [
            *candidates.detected_candidates,
            *candidates.rejected_candidates,
            *candidates.non_l4_mentions,
        ]
    }
    result_candidate_ids = {
        candidate.candidate_id for candidate in result.candidate_resolutions
    }
    unknown_candidate_ids = result_candidate_ids - upstream_candidate_ids
    if unknown_candidate_ids:
        errors.append("result cannot introduce unknown candidate IDs.")

    known_source_units = set(inventory.source_unit_ids)
    known_image_ids = set(inventory.image_ids)
    for assignment in result.page_assignments:
        if assignment.source_unit_id not in known_source_units:
            errors.append(f"unknown source_unit_id in page assignment: {assignment.source_unit_id}")
        unknown_images = set(assignment.image_ids) - known_image_ids
        if unknown_images:
            errors.append("page assignment image_ids must exist in payload image inventory.")

    if errors:
        raise PrimarySupportBoundaryValidationError("; ".join(errors))


def _validate_artifact_consistency(
    classification: SourceDocumentRoleClassificationResult,
    candidates: L4CandidateDetectionResult,
    errors: list[str],
) -> None:
    if classification.document_id != candidates.document_id:
        errors.append("classification and candidate artifacts have different document_id.")
    if classification.source_file_name != candidates.source_file_name:
        errors.append("classification and candidate artifacts have different source_file_name.")
    if classification.document_role.primary_role != candidates.document_role.primary_role:
        errors.append("classification and candidate artifacts have different document_role.")
    if classification.metadata.page_count != candidates.metadata.page_count:
        errors.append("classification and candidate artifacts have different page_count.")


def _validate_payload_consistency(
    classification: SourceDocumentRoleClassificationResult,
    candidates: L4CandidateDetectionResult,
    payload: Mapping[str, Any],
    errors: list[str],
) -> None:
    payload_document_id = _payload_str(payload, "document_id")
    if payload_document_id and payload_document_id != classification.document_id:
        errors.append("payload document_id does not match classification artifact.")
    payload_source_name = _payload_str(payload, "source_file_name")
    if payload_source_name and payload_source_name != classification.source_file_name:
        errors.append("payload source_file_name does not match classification artifact.")
    payload_page_count = _payload_int(payload, "page_count")
    if payload_page_count and payload_page_count != candidates.metadata.page_count:
        errors.append("payload page_count does not match candidate artifact.")


def _validate_diagnostics_consistency(
    candidates: L4CandidateDetectionResult,
    diagnostics: Mapping[str, Any],
    errors: list[str],
) -> None:
    if _diagnostics_str(diagnostics, "schema_version") != candidates.schema_version:
        errors.append("diagnostics schema_version must match candidate artifact schema_version.")
    if _diagnostics_str(diagnostics, "document_id") != candidates.document_id:
        errors.append("diagnostics document_id must match candidate artifact.")
    if _diagnostics_str(diagnostics, "source_file_name") != candidates.source_file_name:
        errors.append("diagnostics source_file_name must match candidate artifact.")
    if _diagnostics_str(diagnostics, "module_version") != "l4_candidate_detection.v1":
        errors.append("diagnostics module_version must be l4_candidate_detection.v1.")


def _validate_candidate_evidence_references(
    candidates: L4CandidateDetectionResult,
    errors: list[str],
) -> None:
    for candidate in [
        *candidates.detected_candidates,
        *candidates.rejected_candidates,
        *candidates.non_l4_mentions,
    ]:
        evidence_ids = {evidence.evidence_id for evidence in candidate.evidence_spans}
        for hint in candidate.downstream_boundary_hints:
            referenced_ids = {
                value
                for value in [hint.start_evidence_id, hint.end_evidence_id]
                if isinstance(value, str)
            }
            missing = referenced_ids - evidence_ids
            if missing:
                errors.append(
                    f"candidate {candidate.candidate_id} has boundary hint evidence IDs "
                    "not present in evidence_spans."
                )


def _candidate_input_fingerprint(candidates: L4CandidateDetectionResult) -> str | None:
    prefix = "input_fingerprint="
    for note in candidates.metadata.notes:
        if note.startswith(prefix):
            return note[len(prefix) :]
    return None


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
