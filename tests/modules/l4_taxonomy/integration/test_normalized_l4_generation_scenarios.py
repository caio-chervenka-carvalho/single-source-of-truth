"""Scenario tests for normalized L4 generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from normalized_l4_generation_helpers import INPUT_ROOT, GoodFakeGenerator, scenario_inputs

from modules.l4_taxonomy.contracts.normalized_l4_generation import (
    NormalizedL4Document,
    NormalizedL4GenerationManifest,
)
from modules.l4_taxonomy.normalized_l4_generation.service import (
    NormalizedL4GenerationService,
)

SCENARIOS = [
    pytest.param(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
        1,
        id="single_l4_zfin60",
    ),
    pytest.param(
        "multi_l4",
        "clearing_job_aids",
        INPUT_ROOT / "multi_l4" / "Clearing job aids",
        4,
        id="multi_l4_clearing",
    ),
    pytest.param(
        "training_reference",
        "a100_slide_deck",
        INPUT_ROOT / "training_reference" / "A100 slide deck",
        2,
        id="training_reference_a100",
    ),
    pytest.param(
        "workshop_weak_source",
        "bsr_control_2_crp_process",
        INPUT_ROOT / "workshop_weak_source" / "BSR – Control 2 & CRP Process",
        0,
        id="workshop_weak_source_bsr_crp",
    ),
]


@pytest.mark.parametrize(("scenario", "slug", "input_dir", "expected_count"), SCENARIOS)
def test_normalized_l4_generation_scenarios(
    scenario: str,
    slug: str,
    input_dir: Path,
    expected_count: int,
    tmp_path: Path,
) -> None:
    plan, diagnostics, text, payload = scenario_inputs(scenario, slug, input_dir)

    manifest = NormalizedL4GenerationService(generator=GoodFakeGenerator()).generate(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
        output_dir=tmp_path,
    )

    assert manifest.generated_l4_count == expected_count
    assert Path(manifest.manifest_path).exists()
    assert Path(manifest.diagnostics_path).exists()
    assert len(list(tmp_path.glob("*.normalized_l4.json"))) == expected_count
    for entry in manifest.generated_l4_documents:
        document = NormalizedL4Document.model_validate_json(Path(entry.output_path).read_text())
        assert document.candidate_id == entry.candidate_id
        assert document.l4_document_id == entry.l4_document_id
        assert document.support_information.introduction_purpose.normalized_text
        assert document.l4_information.normalized_text
        assert document.traceability.l4_instructional_content.source_traceability.source_pages
        assert document.quality_validation.validation_passed is True


def test_multi_l4_generates_four_independent_files(tmp_path: Path) -> None:
    plan, diagnostics, text, payload = scenario_inputs(
        "multi_l4",
        "clearing_job_aids",
        INPUT_ROOT / "multi_l4" / "Clearing job aids",
    )

    manifest = NormalizedL4GenerationService(generator=GoodFakeGenerator()).generate(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
        output_dir=tmp_path,
    )

    candidate_ids = {entry.candidate_id for entry in manifest.generated_l4_documents}
    skipped_ids = {entry.candidate_id for entry in manifest.skipped_candidates}
    assert manifest.generation_status == "completed"
    assert manifest.blocked_candidates == []
    assert candidate_ids == {
        "clearing-automatic-f13",
        "clearing-assignment-correction-fb02",
        "clearing-manual-gl-f03",
        "clearing-charge-off-write-off-difference",
    }
    assert skipped_ids == {
        "clearing-fagll03-investigation-support",
        "clearing-fbb1-journal-support",
    }
    assert "clearing-fagll03-investigation-support" not in candidate_ids
    assert "clearing-fbb1-journal-support" not in candidate_ids
    assert len({entry.l4_document_id for entry in manifest.generated_l4_documents}) == 4

    documents = [
        NormalizedL4Document.model_validate_json(Path(entry.output_path).read_text())
        for entry in manifest.generated_l4_documents
    ]
    by_candidate = {document.candidate_id: document for document in documents}
    f13_text = by_candidate["clearing-automatic-f13"].l4_information.normalized_text.lower()
    assert "fb02" not in f13_text
    fb02_text = by_candidate[
        "clearing-assignment-correction-fb02"
    ].l4_information.normalized_text.lower()
    assert "run automatic clearing" not in fb02_text
    for document in documents:
        planned_ids = {
            image["image_id"]
            for plan_item in plan["generation_plans"]
            if plan_item["candidate_id"] == document.candidate_id
            for image in plan_item["images_to_include"]
            if image["include"]
        }
        assert set(document.l4_information.images).issubset(planned_ids)


def test_training_reference_generates_review_ready_guides(tmp_path: Path) -> None:
    plan, diagnostics, text, payload = scenario_inputs(
        "training_reference",
        "a100_slide_deck",
        INPUT_ROOT / "training_reference" / "A100 slide deck",
    )

    manifest = NormalizedL4GenerationService(generator=GoodFakeGenerator()).generate(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
        output_dir=tmp_path,
    )

    assert manifest.generated_l4_count == 2
    assert manifest.generation_status == "completed"
    assert manifest.blocked_candidates == []
    assert manifest.skipped_candidates == []

    documents = [
        NormalizedL4Document.model_validate_json(Path(entry.output_path).read_text())
        for entry in manifest.generated_l4_documents
    ]
    assert {document.document_status for document in documents} == {"ready_with_warnings"}
    assert {document.candidate_id for document in documents} == {
        "a100-account-usage-guidance-reference",
        "a100-reconciliation-responsibilities-reference",
    }
    for document in documents:
        assert document.quality_validation.validation_passed is True
        assert any(flag.code == "human_review_required" for flag in document.review_flags)
        assert "source document" not in document.l4_information.normalized_text.lower()


def test_workshop_weak_source_zero_output_manifest(tmp_path: Path) -> None:
    plan, diagnostics, text, payload = scenario_inputs(
        "workshop_weak_source",
        "bsr_control_2_crp_process",
        INPUT_ROOT / "workshop_weak_source" / "BSR – Control 2 & CRP Process",
    )

    manifest = NormalizedL4GenerationService(generator=GoodFakeGenerator()).generate(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
        output_dir=tmp_path,
    )

    assert manifest.generated_l4_count == 0
    assert manifest.generation_status == "empty"
    assert manifest.blocked_candidates == []
    assert manifest.skipped_candidates
    assert not list(tmp_path.glob("*.normalized_l4.json"))


def test_persisted_manifest_validates(tmp_path: Path) -> None:
    plan, diagnostics, text, payload = scenario_inputs(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )

    manifest = NormalizedL4GenerationService(generator=GoodFakeGenerator()).generate(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=text,
        payload=payload,
        output_dir=tmp_path,
    )

    persisted = NormalizedL4GenerationManifest.model_validate_json(
        Path(manifest.manifest_path).read_text()
    )
    diagnostics_payload = json.loads(Path(manifest.diagnostics_path).read_text())
    assert persisted.generated_l4_count == 1
    assert diagnostics_payload["module_version"] == "normalized_l4_generation.v1"
    assert diagnostics_payload["skipped_candidate_count"] == 0
