"""Artifact writing helpers for support-context and L4 planning."""

from __future__ import annotations

import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..contracts.support_context_and_l4_generation_plan import (
    SupportContextAndL4PlanResult,
)

MODULE_VERSION = "support_context_and_l4_generation_plan.v1"


def write_support_context_and_l4_plan_artifacts(
    *,
    result: SupportContextAndL4PlanResult | dict[str, Any],
    output_root: Path,
    diagnostics: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write a schema-valid planning result and diagnostics sidecar."""

    parsed = (
        result
        if isinstance(result, SupportContextAndL4PlanResult)
        else SupportContextAndL4PlanResult.model_validate(result)
    )
    role_dir = output_root / parsed.document_role.primary_role.value
    role_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(parsed.document_id)
    result_path = role_dir / f"{slug}.plan.json"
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
        "planning_status": parsed.planning_status.value,
        "upstream_artifacts": parsed.upstream_artifacts.model_dump(mode="json"),
        "input_fingerprint": parsed.upstream_artifacts.input_fingerprint,
        "result_artifact_path": str(result_path),
        "diagnostics": {
            "candidate_context_count": len(parsed.candidate_contexts),
            "generation_plan_count": len(parsed.generation_plans),
            "context_block_count": parsed.traceability_summary.context_block_count,
            "shared_context_count": len(parsed.shared_context_registry),
            "retry_count": parsed.metadata.retry_count,
            "ai_attempted": parsed.diagnostics.ai_attempted,
            "used_ai": parsed.metadata.used_ai,
            "fallback_used": parsed.metadata.fallback_used,
            "fallback_reason": parsed.diagnostics.fallback_reason,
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
