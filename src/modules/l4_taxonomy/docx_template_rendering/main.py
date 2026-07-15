"""Public entry point for deterministic DOCX template rendering."""

from typing import Any

from .renderer import DocxTemplateRenderingService

__all__ = ["render_l4_text_documents"]


def render_l4_text_documents(
    input_artifact_dir: str,
    output_artifact_dir: str,
    template_path: str | None = None,
) -> dict[str, Any]:
    """Render normalized L4 JSON artifacts into DOCX template copies.

    The public boundary returns a JSON-compatible manifest dictionary. External callers do not
    instantiate a renderer class or call phase-specific functions.
    """

    result = DocxTemplateRenderingService().render(
        input_artifact_dir=input_artifact_dir,
        output_artifact_dir=output_artifact_dir,
        template_path=template_path,
    )
    return result.model_dump(mode="json")
