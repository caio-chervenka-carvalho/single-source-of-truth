"""Model invariant tests for normalized L4 generation contracts."""

from __future__ import annotations

import json

import pytest
from normalized_l4_generation_helpers import (
    INPUT_ROOT,
    GoodFakeGenerator,
    scenario_inputs,
)
from pydantic import ValidationError

from modules.l4_taxonomy.contracts.normalized_l4_generation import (
    NormalizedL4Document,
    NormalizedL4GenerationManifest,
)
from modules.l4_taxonomy.normalized_l4_generation.service import (
    NormalizedL4GenerationService,
)


def test_valid_normalized_l4_document_validates(tmp_path) -> None:
    plan, diagnostics, text, payload = scenario_inputs(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )
    manifest = NormalizedL4GenerationService(generator=GoodFakeGenerator()).generate(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
        output_dir=tmp_path,
    )
    document_path = manifest.generated_l4_documents[0].output_path
    document = NormalizedL4Document.model_validate_json(open(document_path).read())

    assert document.schema_version == "normalized_l4.v1"
    assert document.candidate_id == "cfin-zfin60-business-validation-report"
    assert document.l4_information.images


def test_image_registry_rejects_unregistered_placeholder(tmp_path) -> None:
    plan, diagnostics, text, payload = scenario_inputs(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )
    manifest = NormalizedL4GenerationService(generator=GoodFakeGenerator()).generate(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
        output_dir=tmp_path,
    )
    document_path = manifest.generated_l4_documents[0].output_path
    data = json.loads(open(document_path).read())
    data["l4_information"]["normalized_text"] += "\n\n{{image_999}}"

    with pytest.raises(ValidationError, match="unregistered image placeholders"):
        NormalizedL4Document.model_validate(data)


def test_manifest_rejects_count_mismatch() -> None:
    with pytest.raises(ValidationError, match="generated_l4_count"):
        NormalizedL4GenerationManifest.model_validate(
            {
                "document_id": "doc",
                "source_file_name": "doc.pdf",
                "generation_status": "completed",
                "generated_l4_count": 1,
                "generated_l4_documents": [],
                "blocked_candidates": [],
                "review_flags": [],
                "diagnostics_path": None,
                "manifest_path": None,
                "metadata": {},
            }
        )
