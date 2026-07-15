"""Artifact writing helpers for normalized L4 generation."""

from __future__ import annotations

import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..contracts.normalized_l4_generation import (
    GeneratedL4ManifestEntry,
    NormalizedL4Document,
    NormalizedL4GenerationManifest,
)

MODULE_VERSION = "normalized_l4_generation.v1"


def write_normalized_l4_document(
    *,
    document: NormalizedL4Document,
    output_dir: Path,
) -> tuple[Path, GeneratedL4ManifestEntry]:
    """Persist one normalized L4 JSON document."""

    output_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(document.l4_title or document.candidate_id)
    path = output_dir / f"{slug}.normalized_l4.json"
    path.write_text(
        json.dumps(document.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
    )
    entry = GeneratedL4ManifestEntry(
        candidate_id=document.candidate_id,
        l4_document_id=document.l4_document_id,
        output_path=str(path),
        document_status=document.document_status,
    )
    return path, entry


def write_manifest_and_diagnostics(
    *,
    manifest: NormalizedL4GenerationManifest,
    output_dir: Path,
    diagnostics: dict[str, Any],
) -> NormalizedL4GenerationManifest:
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
        "run_id": str(uuid.uuid4()),
        "generated_at": datetime.now(UTC).isoformat(),
        "module_version": MODULE_VERSION,
        "schema_version": final_manifest.schema_version,
        "document_id": final_manifest.document_id,
        "source_file_name": final_manifest.source_file_name,
        "generation_status": final_manifest.generation_status.value,
        "generated_l4_count": final_manifest.generated_l4_count,
        "blocked_candidate_count": len(final_manifest.blocked_candidates),
        "skipped_candidate_count": len(final_manifest.skipped_candidates),
        "manifest_path": str(manifest_path),
        "diagnostics": diagnostics,
    }
    diagnostics_path.write_text(
        json.dumps(diagnostics_payload, indent=2, ensure_ascii=False) + "\n"
    )
    return final_manifest


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower())
    return re.sub(r"_+", "_", slug).strip("_") or "normalized_l4"
