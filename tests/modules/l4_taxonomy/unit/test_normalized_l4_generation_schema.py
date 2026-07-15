"""Generated schema tests for normalized L4 generation."""

from __future__ import annotations

import json
from pathlib import Path

from modules.l4_taxonomy.contracts.normalized_l4_generation import NormalizedL4Document

REPO_ROOT = Path(__file__).resolve().parents[4]
SCHEMA_PATH = REPO_ROOT / "schemas" / "normalized_l4_generation.schema.json"


def test_generated_schema_is_committed() -> None:
    schema = json.loads(SCHEMA_PATH.read_text())

    assert schema["title"] == "NormalizedL4Document"
    assert schema["properties"]["schema_version"]["default"] == "normalized_l4.v1"


def test_committed_schema_matches_model_generation() -> None:
    committed = json.loads(SCHEMA_PATH.read_text())
    generated = NormalizedL4Document.model_json_schema()

    assert committed == generated
