"""Business validators for L4 candidate detection."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from ..contracts.l4_candidate_detection import (
    DocumentRole,
    L4CandidateDetectionResult,
)
from ..source_document_role_classification.models import (
    EstimatedL4Cardinality,
    SourceDocumentRoleClassificationResult,
)
from .exceptions import CandidateDetectionInputError
from .signals import CandidateDetectionSignals


def validate_candidate_detection_inputs(
    *,
    classification_artifact: Mapping[str, Any],
    document_text: str,
    payload: Mapping[str, Any],
) -> SourceDocumentRoleClassificationResult:
    """Validate and parse candidate-detection runtime inputs."""

    if not isinstance(classification_artifact, Mapping) or not classification_artifact:
        raise CandidateDetectionInputError("classification_artifact is required.")
    if not isinstance(document_text, str):
        raise CandidateDetectionInputError("document_text must be a string.")
    if not document_text.strip():
        raise CandidateDetectionInputError("document_text cannot be empty.")
    if not isinstance(payload, Mapping) or not payload:
        raise CandidateDetectionInputError("payload must be a non-empty mapping.")

    try:
        classification = SourceDocumentRoleClassificationResult.model_validate(
            classification_artifact
        )
    except ValidationError as exc:
        raise CandidateDetectionInputError(
            "classification_artifact does not match the approved source-role contract."
        ) from exc

    payload_document_id = _payload_str(payload, "document_id")
    if payload_document_id and payload_document_id != classification.document_id:
        raise CandidateDetectionInputError(
            "classification_artifact document_id does not match payload document_id."
        )

    payload_source_name = _payload_str(payload, "source_file_name")
    if payload_source_name and payload_source_name != classification.source_file_name:
        raise CandidateDetectionInputError(
            "classification_artifact source_file_name does not match payload source_file_name."
        )

    page_count = _payload_int(payload, "page_count") or classification.metadata.page_count
    if page_count is None or page_count < 1:
        raise CandidateDetectionInputError("A valid page_count is required.")

    return classification


def validate_candidate_detection_result(
    *,
    result: L4CandidateDetectionResult,
    classification: SourceDocumentRoleClassificationResult,
    signals: CandidateDetectionSignals,
) -> None:
    """Validate business consistency beyond the strict output contract."""

    errors: list[str] = []

    if result.document_id != classification.document_id:
        errors.append("result document_id must match the classification artifact.")
    if result.source_file_name != classification.source_file_name:
        errors.append("result source_file_name must match the classification artifact.")
    if result.document_role.primary_role != classification.document_role.primary_role:
        errors.append("result document_role must match the classification artifact.")
    if result.metadata.page_count != signals.page_count:
        errors.append("result metadata.page_count must match the processed payload.")

    generatable = [
        candidate
        for candidate in [
            *result.detected_candidates,
            *result.rejected_candidates,
            *result.non_l4_mentions,
        ]
        if candidate.should_generate_l4
    ]
    if (
        classification.document_role.primary_role == DocumentRole.SINGLE_L4
        and len(generatable) > 1
    ):
        errors.append("single_l4 sources cannot emit multiple generatable L4 candidates.")
    if classification.document_role.primary_role in {
        DocumentRole.TRAINING_REFERENCE,
        DocumentRole.WORKSHOP_WEAK_SOURCE,
    } and generatable:
        errors.append("training/reference and weak workshop sources cannot generate L4s.")
    if classification.estimated_l4_cardinality == EstimatedL4Cardinality.ZERO and generatable:
        errors.append("zero-cardinality classifications cannot generate L4s.")

    global_supporting_names = {
        reference.name.upper() for reference in result.global_supporting_processes
    }
    for candidate in result.detected_candidates:
        primary = candidate.primary_t_code_or_app
        if primary is None:
            continue
        primary_name = primary.name.upper()
        if primary_name in global_supporting_names:
            errors.append(
                f"{primary.name} cannot be both a primary candidate reference and a global "
                "supporting process."
            )
        supporting_names = {
            reference.name.upper() for reference in candidate.supporting_t_codes_or_apps
        }
        if primary_name in supporting_names:
            errors.append(
                f"{primary.name} cannot be both primary and supporting in one candidate."
            )

    if errors:
        raise ValueError("; ".join(errors))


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
