"""JSON Schema tests for the primary/support boundary contract."""

import json
from pathlib import Path

from modules.l4_taxonomy.contracts.primary_support_boundary_detection import (
    PrimarySupportBoundaryResult,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
SCHEMA_PATH = REPO_ROOT / "schemas" / "primary_support_boundary_detection.schema.json"


def test_schema_file_loads() -> None:
    schema = json.loads(SCHEMA_PATH.read_text())

    assert schema["properties"]["schema_version"]["const"] == (
        "primary_support_boundary_detection.v1"
    )
    assert "candidate_resolutions" in schema["properties"]
    assert "process_relationships" in schema["properties"]
    assert "page_assignments" in schema["properties"]


def test_schema_file_matches_pydantic_generation() -> None:
    schema = json.loads(SCHEMA_PATH.read_text())

    assert schema == PrimarySupportBoundaryResult.model_json_schema()
