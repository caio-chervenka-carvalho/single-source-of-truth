"""JSON Schema tests for the L4 candidate detection contract."""

import json
from pathlib import Path

from modules.l4_taxonomy.contracts.l4_candidate_detection import L4CandidateDetectionResult

REPO_ROOT = Path(__file__).resolve().parents[4]
SCHEMA_PATH = REPO_ROOT / "schemas" / "l4_candidate_detection.schema.json"


def test_schema_file_loads() -> None:
    schema = json.loads(SCHEMA_PATH.read_text())

    assert schema["properties"]["schema_version"]["const"] == "l4_candidate_detection.v1"
    assert "detected_candidates" in schema["properties"]
    assert "rejected_candidates" in schema["properties"]
    assert "non_l4_mentions" in schema["properties"]


def test_schema_file_matches_pydantic_generation() -> None:
    schema = json.loads(SCHEMA_PATH.read_text())

    assert schema == L4CandidateDetectionResult.model_json_schema()
