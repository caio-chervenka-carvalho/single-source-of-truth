"""Gated real OpenAI integration test for normalized L4 generation."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from normalized_l4_generation_helpers import INPUT_ROOT, scenario_inputs

from configuration.settings import Settings
from modules.l4_taxonomy.contracts.normalized_l4_generation import (
    NormalizedL4GenerationManifest,
)
from modules.l4_taxonomy.normalized_l4_generation.service import (
    NormalizedL4GenerationService,
)


@pytest.mark.skipif(
    os.environ.get("SST_RUN_REAL_OPENAI_TESTS") != "true",
    reason="Real OpenAI normalized L4 test requires SST_RUN_REAL_OPENAI_TESTS=true.",
)
def test_real_openai_normalized_l4_generation_single_l4(tmp_path: Path) -> None:
    settings = Settings()
    if settings.openai_api_key is None:
        pytest.skip("OPENAI_API_KEY or SST_OPENAI_API_KEY is not configured.")

    plan, diagnostics, text, payload = scenario_inputs(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )

    manifest = NormalizedL4GenerationService(settings=settings).generate(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
        output_dir=tmp_path,
    )

    parsed = NormalizedL4GenerationManifest.model_validate(manifest)
    assert parsed.generated_l4_count == 1, parsed.blocked_candidates
    assert parsed.metadata["ai_attempted"] is True
