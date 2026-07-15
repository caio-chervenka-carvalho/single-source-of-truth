"""Failure-document assembly tests for DOCX template rendering."""

from __future__ import annotations

import json
from pathlib import Path

from modules.l4_taxonomy.docx_template_rendering.failure_document import (
    build_failure_document_content,
)

INPUT_DIR = Path(
    "artifacts/normalized_l4_generation/workshop_weak_source/bsr_control_2_crp_process"
)


def test_failure_document_content_uses_manifest_and_diagnostics() -> None:
    manifest = json.loads((INPUT_DIR / "manifest.json").read_text())
    diagnostics = json.loads((INPUT_DIR / "diagnostics.json").read_text())

    content = build_failure_document_content(
        input_artifact_dir=INPUT_DIR,
        upstream_manifest=manifest,
        upstream_diagnostics=diagnostics,
    )

    assert content.process_name == "BSR – Control 2 & CRP Process"
    assert content.generation_status == "empty"
    assert "Executable procedural step sequence" in content.failure_reasons
    assert "L4 Document Not Generated" in content.section_texts["failure_reason"]
    assert "Human review required: Yes" in content.section_texts["failure_reason"]
    assert "bsr-crp-process-overview" in content.section_texts["failure_reason"]
    assert set(content.section_texts) == {
        "introduction_purpose",
        "failure_reason",
        "sub_process_general_concepts",
    }
    assert content.fallback_attempted is False
    assert content.fallback_used is False


def test_failure_document_uses_fallback_only_when_deterministic_content_is_sparse(
    tmp_path: Path,
) -> None:
    calls: list[dict] = []

    def fallback_provider(payload: dict) -> dict[str, str]:
        calls.append(payload)
        return {
            "introduction_purpose": "Grounded fallback introduction.",
            "failure_reason": "Grounded fallback reason.",
            "sub_process_general_concepts": "Grounded fallback context.",
        }

    content = build_failure_document_content(
        input_artifact_dir=tmp_path,
        upstream_manifest=None,
        upstream_diagnostics=None,
        fallback_provider=fallback_provider,
    )

    assert content.fallback_attempted is True
    assert content.fallback_used is True
    assert len(calls) == 1
    assert content.section_texts == {
        "introduction_purpose": "Grounded fallback introduction.",
        "failure_reason": "Grounded fallback reason.",
        "sub_process_general_concepts": "Grounded fallback context.",
    }


def test_failure_document_does_not_call_fallback_when_manifest_has_reason() -> None:
    manifest = json.loads((INPUT_DIR / "manifest.json").read_text())
    calls: list[dict] = []

    content = build_failure_document_content(
        input_artifact_dir=INPUT_DIR,
        upstream_manifest=manifest,
        upstream_diagnostics=None,
        fallback_provider=lambda payload: calls.append(payload) or {},
    )

    assert calls == []
    assert content.fallback_attempted is False
    assert "Executable procedural step sequence" in content.section_texts["failure_reason"]
