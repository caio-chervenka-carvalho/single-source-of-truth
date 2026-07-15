"""Public API and filename tests for DOCX template rendering."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from modules.l4_taxonomy.docx_template_rendering import main as main_module
from modules.l4_taxonomy.docx_template_rendering.main import render_l4_text_documents
from modules.l4_taxonomy.docx_template_rendering.renderer import _sanitize_filename


def test_main_module_exposes_one_function_only() -> None:
    functions = [
        name
        for name, value in inspect.getmembers(main_module, inspect.isfunction)
        if value.__module__ == main_module.__name__
    ]

    assert functions == ["render_l4_text_documents"]


def test_public_api_returns_json_serializable_manifest(tmp_path: Path) -> None:
    result = render_l4_text_documents(
        input_artifact_dir="artifacts/normalized_l4_generation/single_l4",
        output_artifact_dir=str(tmp_path),
    )

    assert isinstance(result, dict)
    json.dumps(result)
    assert result["schema_version"] == "docx_template_rendering_manifest.v1"
    assert result["generated_docx_count"] == 1


def test_filename_sanitization_preserves_readability() -> None:
    assert (
        _sanitize_filename("Manually Clear G/L Open Items with F-03", "candidate")
        == "Manually Clear G-L Open Items with F-03"
    )
    assert _sanitize_filename("  <>  ", "candidate/id") == "candidate-id"


def test_ai_imports_are_isolated_to_failure_fallback_module() -> None:
    module_root = Path("src/modules/l4_taxonomy/docx_template_rendering")
    forbidden = ("langchain", "langgraph", "embedding", "llm")
    sources = {
        path.name: path.read_text().lower()
        for path in module_root.glob("*.py")
        if path.name != "failure_ai.py"
    }

    assert not any(token in source for source in sources.values() for token in forbidden)
    assert "langchain_openai" in (module_root / "failure_ai.py").read_text().lower()
