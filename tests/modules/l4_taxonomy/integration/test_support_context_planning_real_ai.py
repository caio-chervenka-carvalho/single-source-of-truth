"""Gated real OpenAI integration test for support-context and L4 planning."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from configuration.settings import Settings
from modules.l4_taxonomy.contracts.support_context_and_l4_generation_plan import (
    SupportContextAndL4PlanResult,
)
from modules.l4_taxonomy.support_context_and_l4_generation_plan.service import (
    SupportContextAndL4PlanningService,
)

REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.skipif(
    os.environ.get("SST_RUN_REAL_OPENAI_TESTS") != "true",
    reason="Real OpenAI planning test requires SST_RUN_REAL_OPENAI_TESTS=true.",
)
def test_real_openai_support_context_planning_path_single_l4() -> None:
    settings = Settings()
    if settings.openai_api_key is None:
        pytest.skip("OPENAI_API_KEY or SST_OPENAI_API_KEY is not configured.")

    scenario = "single_l4"
    slug = "cfin_zfin60_job_aid"
    input_dir = (
        REPO_ROOT
        / "input_examples"
        / "l4_candidate_detection"
        / "single_l4"
        / "CFIN ZFIN60 job Aid"
    )
    boundary_root = REPO_ROOT / "artifacts" / "primary_support_boundary_detection"
    boundary = json.loads((boundary_root / scenario / f"{slug}.boundaries.json").read_text())
    diagnostics = json.loads((boundary_root / scenario / f"{slug}.diagnostics.json").read_text())
    text = (input_dir / "text.txt").read_text(errors="replace")
    payload = json.loads((input_dir / "payload.json").read_text())

    result = SupportContextAndL4PlanningService(settings=settings).build(
        boundary_artifact=boundary,
        boundary_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
    )

    parsed = SupportContextAndL4PlanResult.model_validate(result)
    assert parsed.diagnostics.ai_attempted is True
    assert parsed.metadata.used_ai is True, parsed.diagnostics.fallback_reason
    assert parsed.metadata.fallback_used is False
    assert parsed.generation_plans
