"""Retry and repair tests for normalized L4 generation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from normalized_l4_generation_helpers import (
    INPUT_ROOT,
    AlwaysFailGenerator,
    FailThenGoodGenerator,
    MissingThenRepairGenerator,
    scenario_inputs,
)

from modules.l4_taxonomy.normalized_l4_generation import service as service_module
from modules.l4_taxonomy.normalized_l4_generation.service import (
    NormalizedL4GenerationService,
)


def test_generation_retries_malformed_output_then_succeeds(tmp_path) -> None:
    plan, diagnostics, text, payload = scenario_inputs(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )
    generator = FailThenGoodGenerator()
    settings = SimpleNamespace(
        normalized_l4_generation_ai_max_retries=1,
        normalized_l4_generation_repair_max_retries=1,
    )

    manifest = NormalizedL4GenerationService(
        settings=settings,
        generator=generator,
    ).generate(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
        output_dir=tmp_path,
    )

    assert generator.calls == 2
    assert manifest.generated_l4_count == 1
    assert manifest.blocked_candidates == []


def test_validation_repair_places_missing_images(tmp_path) -> None:
    plan, diagnostics, text, payload = scenario_inputs(
        "multi_l4",
        "clearing_job_aids",
        INPUT_ROOT / "multi_l4" / "Clearing job aids",
    )
    generator = MissingThenRepairGenerator()
    settings = SimpleNamespace(
        normalized_l4_generation_ai_max_retries=0,
        normalized_l4_generation_repair_max_retries=1,
    )

    manifest = NormalizedL4GenerationService(
        settings=settings,
        generator=generator,
    ).generate(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
        output_dir=tmp_path,
    )

    assert manifest.generated_l4_count == 4
    assert generator.calls == 8
    assert all(
        entry.document_status in {"ready_for_docx", "ready_with_warnings"}
        for entry in manifest.generated_l4_documents
    )


def test_generation_blocks_after_retry_exhaustion(tmp_path) -> None:
    plan, diagnostics, text, payload = scenario_inputs(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )
    generator = AlwaysFailGenerator()
    settings = SimpleNamespace(
        normalized_l4_generation_ai_max_retries=1,
        normalized_l4_generation_repair_max_retries=0,
    )

    manifest = NormalizedL4GenerationService(
        settings=settings,
        generator=generator,
    ).generate(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
        output_dir=tmp_path,
    )

    assert generator.calls == 2
    assert manifest.generated_l4_count == 0
    assert manifest.generation_status == "blocked"
    assert manifest.blocked_candidates[0].candidate_id == "cfin-zfin60-business-validation-report"
    assert "TimeoutError: provider timeout" == manifest.blocked_candidates[0].reason
    diagnostics = json.loads(Path(manifest.diagnostics_path).read_text())
    candidate_diagnostics = diagnostics["diagnostics"]["candidate_diagnostics"][0]
    assert candidate_diagnostics["failure_stage"] == "provider_invocation"
    assert candidate_diagnostics["failure_reason"] == "TimeoutError: provider timeout"


def test_generation_does_not_retry_non_retryable_provider_errors(tmp_path) -> None:
    class FakeInsufficientQuotaError(Exception):
        status_code = 429
        code = "insufficient_quota"

        def __init__(self) -> None:
            super().__init__("You exceeded your current quota.")

    class InsufficientQuotaGenerator:
        model_name = "fake-openai"

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, **kwargs):
            self.calls += 1
            raise FakeInsufficientQuotaError()

    plan, diagnostics, text, payload = scenario_inputs(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )
    generator = InsufficientQuotaGenerator()
    settings = SimpleNamespace(
        normalized_l4_generation_ai_max_retries=2,
        normalized_l4_generation_repair_max_retries=0,
    )

    manifest = NormalizedL4GenerationService(
        settings=settings,
        generator=generator,
    ).generate(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
        output_dir=tmp_path,
    )

    assert generator.calls == 1
    assert manifest.generated_l4_count == 0
    assert manifest.blocked_candidates[0].reason.startswith(
        "FakeInsufficientQuotaError: status_code=429; code=insufficient_quota"
    )
    assert {flag.code for flag in manifest.review_flags} == {"ai_generation_failed"}
    diagnostics_payload = json.loads(Path(manifest.diagnostics_path).read_text())
    candidate_diagnostics = diagnostics_payload["diagnostics"]["candidate_diagnostics"][0]
    assert candidate_diagnostics["retry_count"] == 0
    assert candidate_diagnostics["failure_stage"] == "provider_non_retryable"
    assert candidate_diagnostics["non_retryable"] is True


def test_default_generator_tolerates_legacy_settings_without_timeout(monkeypatch) -> None:
    class FakeSecret:
        def get_secret_value(self) -> str:
            return "fake"

    class FakeLangChainGenerator:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.model_name = kwargs["model_name"]

    monkeypatch.setattr(
        service_module,
        "LangChainNormalizedL4Generator",
        FakeLangChainGenerator,
    )

    service = NormalizedL4GenerationService(
        settings=SimpleNamespace(
            enable_ai_normalized_l4_generation=True,
            openai_api_key=FakeSecret(),
            openai_model="fake-model",
        )
    )

    assert service.generator.kwargs["timeout_seconds"] == 60.0
    assert service.generator.kwargs["provider_max_retries"] == 0


def test_default_generator_prefers_normalized_l4_timeout_override(monkeypatch) -> None:
    class FakeSecret:
        def get_secret_value(self) -> str:
            return "fake"

    class FakeLangChainGenerator:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.model_name = kwargs["model_name"]

    monkeypatch.setattr(
        service_module,
        "LangChainNormalizedL4Generator",
        FakeLangChainGenerator,
    )

    service = NormalizedL4GenerationService(
        settings=SimpleNamespace(
            enable_ai_normalized_l4_generation=True,
            openai_api_key=FakeSecret(),
            openai_model="fake-model",
            openai_timeout_seconds=60.0,
            normalized_l4_generation_openai_timeout_seconds=240.0,
        )
    )

    assert service.generator.kwargs["timeout_seconds"] == 240.0
