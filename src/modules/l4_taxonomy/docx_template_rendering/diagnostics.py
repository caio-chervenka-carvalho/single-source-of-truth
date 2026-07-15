"""Artifact writing helpers for DOCX template rendering."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import DocxTemplateRenderingManifest

MODULE_VERSION = "docx_template_rendering.v1"


def write_manifest_and_diagnostics(
    *,
    manifest: DocxTemplateRenderingManifest,
    output_dir: Path,
    diagnostics: dict[str, Any],
) -> DocxTemplateRenderingManifest:
    """Persist manifest and diagnostics sidecar, returning the final manifest."""

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    diagnostics_path = output_dir / "diagnostics.json"
    final_manifest = manifest.model_copy(
        update={
            "manifest_path": str(manifest_path),
            "diagnostics_path": str(diagnostics_path),
        }
    )
    manifest_path.write_text(
        json.dumps(final_manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
    )
    diagnostics_payload = {
        "run_id": final_manifest.run_id,
        "generated_at": datetime.now(UTC).isoformat(),
        "module_version": MODULE_VERSION,
        "schema_version": final_manifest.schema_version,
        "source_artifact_dir": final_manifest.source_artifact_dir,
        "template_path": final_manifest.template_path,
        "output_dir": final_manifest.output_dir,
        "rendering_status": final_manifest.rendering_status.value,
        "normalized_l4_input_count": final_manifest.normalized_l4_input_count,
        "generated_docx_count": final_manifest.generated_docx_count,
        "failure_docx_generated": final_manifest.failure_docx_generated,
        "temporary_render_root": final_manifest.temporary_render_root,
        "manifest_path": str(manifest_path),
        "diagnostics_path": str(diagnostics_path),
        "diagnostics": diagnostics,
    }
    diagnostics_path.write_text(
        json.dumps(diagnostics_payload, indent=2, ensure_ascii=False) + "\n"
    )
    return final_manifest
