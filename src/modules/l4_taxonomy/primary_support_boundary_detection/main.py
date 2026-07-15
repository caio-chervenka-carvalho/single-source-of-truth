"""Public entry point for primary/supporting process and boundary detection."""

from collections.abc import Mapping
from typing import Any

from .service import PrimarySupportBoundaryService


def resolve_primary_support_and_boundaries(
    classification_artifact: Mapping[str, Any],
    candidate_artifact: Mapping[str, Any],
    diagnostics_artifact: Mapping[str, Any],
    document_text: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve primary/supporting roles and final source boundaries.

    The final public boundary returns a JSON-compatible dictionary generated from the validated
    Pydantic result model. It does not return raw model output.
    """

    service = PrimarySupportBoundaryService()
    result = service.resolve(
        classification_artifact=classification_artifact,
        candidate_artifact=candidate_artifact,
        diagnostics_artifact=diagnostics_artifact,
        document_text=document_text,
        payload=payload,
    )
    return result.model_dump(mode="json")
