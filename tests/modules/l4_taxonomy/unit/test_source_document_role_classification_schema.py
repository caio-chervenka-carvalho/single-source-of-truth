"""JSON Schema tests for the source document role classification contract."""

import json
from pathlib import Path

from modules.l4_taxonomy.source_document_role_classification.models import (
    SourceDocumentRoleClassificationResult,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
SCHEMA_PATH = REPO_ROOT / "schemas" / "source_document_role_classification.schema.json"


def test_schema_file_loads() -> None:
    schema = json.loads(SCHEMA_PATH.read_text())

    assert schema["properties"]["schema_version"]["const"] == (
        "source_document_role_classification.v1"
    )
    assert "document_role" in schema["properties"]
    assert "estimated_l4_cardinality" in schema["properties"]
    assert "classification_evidence" in schema["properties"]


def test_schema_file_matches_pydantic_generation() -> None:
    schema = json.loads(SCHEMA_PATH.read_text())

    assert schema == SourceDocumentRoleClassificationResult.model_json_schema()
