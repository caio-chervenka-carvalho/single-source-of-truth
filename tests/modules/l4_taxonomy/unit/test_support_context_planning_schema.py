"""Generated schema tests for support-context and L4 planning."""

from __future__ import annotations

import json
from pathlib import Path

from modules.l4_taxonomy.contracts.support_context_and_l4_generation_plan import (
    SupportContextAndL4PlanResult,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
SCHEMA_PATH = REPO_ROOT / "schemas" / "support_context_and_l4_generation_plan.schema.json"


def test_generated_schema_is_committed() -> None:
    schema = json.loads(SCHEMA_PATH.read_text())

    assert schema["title"] == "SupportContextAndL4PlanResult"
    assert schema["properties"]["schema_version"]["default"] == (
        "support_context_and_l4_generation_plan.v1"
    )


def test_committed_schema_matches_model_generation() -> None:
    committed = json.loads(SCHEMA_PATH.read_text())
    generated = SupportContextAndL4PlanResult.model_json_schema()

    assert committed == generated
