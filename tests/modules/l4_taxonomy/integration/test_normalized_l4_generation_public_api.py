"""Public API tests for normalized L4 generation."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from normalized_l4_generation_helpers import INPUT_ROOT, GoodFakeGenerator, scenario_inputs

from modules.l4_taxonomy.contracts.normalized_l4_generation import NormalizedL4Document
from modules.l4_taxonomy.normalized_l4_generation.main import generate_normalized_l4_documents


class PatchedLangChainGenerator(GoodFakeGenerator):
    """Public API patch target that accepts LangChain constructor kwargs."""

    def __init__(self, **kwargs) -> None:
        super().__init__()


def test_public_api_returns_json_serializable_manifest(monkeypatch, tmp_path: Path) -> None:
    from modules.l4_taxonomy.normalized_l4_generation import service as service_module

    monkeypatch.setenv("SST_OPENAI_API_KEY", "fake")
    monkeypatch.setenv("SST_ENABLE_AI_NORMALIZED_L4_GENERATION", "true")
    monkeypatch.setattr(
        service_module,
        "LangChainNormalizedL4Generator",
        PatchedLangChainGenerator,
    )
    plan, diagnostics, text, payload = scenario_inputs(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )

    manifest = generate_normalized_l4_documents(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
        output_dir=str(tmp_path),
    )

    assert isinstance(manifest, dict)
    json.dumps(manifest)
    assert manifest["schema_version"] == "normalized_l4_generation_manifest.v1"
    assert manifest["generated_l4_count"] == 1
    output_path = Path(manifest["generated_l4_documents"][0]["output_path"])
    assert output_path.exists()
    document = NormalizedL4Document.model_validate_json(output_path.read_text())
    assert document.candidate_id == "cfin-zfin60-business-validation-report"


def test_main_module_exposes_one_function_only() -> None:
    from modules.l4_taxonomy.normalized_l4_generation import main as main_module

    functions = [
        name
        for name, value in inspect.getmembers(main_module, inspect.isfunction)
        if value.__module__ == main_module.__name__
    ]

    assert functions == ["generate_normalized_l4_documents"]
