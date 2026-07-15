"""Artifact writing helpers for L4 candidate detection."""

from __future__ import annotations

import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..contracts.l4_candidate_detection import L4CandidateDetectionResult

MODULE_VERSION = "l4_candidate_detection.v1"


def write_candidate_detection_artifacts(
    *,
    result: L4CandidateDetectionResult | dict[str, Any],
    output_root: Path,
    classification_artifact_path: Path | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write a schema-valid result and a diagnostics sidecar artifact."""

    parsed = (
        result
        if isinstance(result, L4CandidateDetectionResult)
        else L4CandidateDetectionResult.model_validate(result)
    )
    role_dir = output_root / parsed.document_role.primary_role.value
    role_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(parsed.document_id)
    result_path = role_dir / f"{slug}.candidates.json"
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
        "classification_artifact_path": (
            str(classification_artifact_path) if classification_artifact_path else None
        ),
        "input_fingerprint": _input_fingerprint(parsed),
        "result_artifact_path": str(result_path),
        "diagnostics": diagnostics or {},
    }
    diagnostics_path.write_text(
        json.dumps(diagnostics_payload, indent=2, ensure_ascii=False) + "\n"
    )
    return result_path, diagnostics_path


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower())
    return re.sub(r"_+", "_", slug).strip("_") or "document"


def _input_fingerprint(result: L4CandidateDetectionResult) -> str | None:
    prefix = "input_fingerprint="
    for note in result.metadata.notes:
        if note.startswith(prefix):
            return note[len(prefix) :]
    return None
