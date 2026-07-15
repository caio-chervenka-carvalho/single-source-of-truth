"""Artifact writing helpers for primary/support boundary detection."""

from __future__ import annotations

import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..contracts.primary_support_boundary_detection import PrimarySupportBoundaryResult

MODULE_VERSION = "primary_support_boundary_detection.v1"


def write_primary_support_boundary_artifacts(
    *,
    result: PrimarySupportBoundaryResult | dict[str, Any],
    output_root: Path,
    diagnostics: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write a schema-valid boundary result and diagnostics sidecar."""

    parsed = (
        result
        if isinstance(result, PrimarySupportBoundaryResult)
        else PrimarySupportBoundaryResult.model_validate(result)
    )
    role_dir = output_root / parsed.document_role.primary_role.value
    role_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(parsed.document_id)
    result_path = role_dir / f"{slug}.boundaries.json"
    diagnostics_path = role_dir / f"{slug}.diagnostics.json"

    result_path.write_text(
        json.dumps(parsed.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
    )
    diagnostics_payload = {
        "run_id": str(uuid.uuid4()),
        "generated_at": datetime.now(UTC).isoformat(),
        "module_version": MODULE_VERSION,
        "schema_version": parsed.schema_version,
        "document_id": parsed.document_id,
        "source_file_name": parsed.source_file_name,
        "document_role": parsed.document_role.primary_role.value,
        "resolution_status": parsed.resolution_status.value,
        "upstream_artifacts": parsed.upstream_artifacts.model_dump(mode="json"),
        "input_fingerprint": parsed.upstream_artifacts.input_fingerprint,
        "result_artifact_path": str(result_path),
        "diagnostics": {
            "candidate_resolution_count": len(parsed.candidate_resolutions),
            "confirmed_candidate_count": parsed.traceability_summary.confirmed_candidate_count,
            "relationship_count": len(parsed.process_relationships),
            "page_assignment_count": len(parsed.page_assignments),
            "unassigned_page_count": len(parsed.unassigned_pages),
            "retry_count": parsed.metadata.retry_count,
            "used_ai": parsed.metadata.used_ai,
            "fallback_used": parsed.metadata.fallback_used,
            **(diagnostics or {}),
        },
    }
    diagnostics_path.write_text(
        json.dumps(diagnostics_payload, indent=2, ensure_ascii=False) + "\n"
    )
    return result_path, diagnostics_path


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower())
    return re.sub(r"_+", "_", slug).strip("_") or "document"
