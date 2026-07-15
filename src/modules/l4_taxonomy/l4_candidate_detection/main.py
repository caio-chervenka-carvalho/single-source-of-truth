"""Public entry point for L4 candidate detection."""

from collections.abc import Mapping
from typing import Any

from .service import L4CandidateDetectionService


def detect_l4_candidates(
    classification_artifact: Mapping[str, Any],
    document_text: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Detect possible L4 candidates from one processed source document.

    The public boundary intentionally returns a plain JSON-compatible dictionary so callers can
    persist or validate it against ``schemas/l4_candidate_detection.schema.json`` without importing
    Python model classes.
    """

    service = L4CandidateDetectionService()
    result = service.detect(
        classification_artifact=classification_artifact,
        document_text=document_text,
        payload=payload,
    )
    return result.model_dump(mode="json")
