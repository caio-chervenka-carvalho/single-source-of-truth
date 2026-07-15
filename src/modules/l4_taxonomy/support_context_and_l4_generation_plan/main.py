"""Public entry point for support-context classification and L4 generation planning."""

from collections.abc import Mapping
from typing import Any

from .service import SupportContextAndL4PlanningService


def build_support_context_and_l4_plans(
    boundary_artifact: Mapping[str, Any],
    boundary_diagnostics_artifact: Mapping[str, Any],
    document_text: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Build support-context classifications and downstream L4 generation plans.

    The public boundary returns a JSON-compatible dictionary generated from the validated Pydantic
    result model. External callers do not instantiate a service class.
    """

    service = SupportContextAndL4PlanningService()
    result = service.build(
        boundary_artifact=boundary_artifact,
        boundary_diagnostics_artifact=boundary_diagnostics_artifact,
        document_text=document_text,
        payload=payload,
    )
    return result.model_dump(mode="json")
