"""Public entry point for normalized L4 generation."""

from typing import Any

from .service import NormalizedL4GenerationService

__all__ = ["generate_normalized_l4_documents"]


def generate_normalized_l4_documents(
    generation_plan_artifact: dict,
    generation_diagnostics_artifact: dict,
    document_text: str,
    payload: dict,
    output_dir: str,
) -> dict[str, Any]:
    """Generate one independent normalized L4 JSON file per approved candidate.

    The public boundary returns a JSON-compatible manifest dictionary. External callers do not
    instantiate a service, graph, generator, or validator class.
    """

    service = NormalizedL4GenerationService()
    manifest = service.generate(
        generation_plan_artifact=generation_plan_artifact,
        generation_diagnostics_artifact=generation_diagnostics_artifact,
        document_text=document_text,
        payload=payload,
        output_dir=output_dir,
    )
    return manifest.model_dump(mode="json")
