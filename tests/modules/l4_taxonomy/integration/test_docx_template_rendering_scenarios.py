"""Scenario tests for deterministic DOCX template rendering."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest
from docx import Document
from PIL import Image

from modules.l4_taxonomy.docx_template_rendering.image_replacer import resolve_image_path
from modules.l4_taxonomy.docx_template_rendering.main import render_l4_text_documents
from modules.l4_taxonomy.docx_template_rendering.validators import load_normalized_l4_document

SUCCESS_BUSINESS_PLACEHOLDERS = {
    "{{l4_title}}",
    "{{introduction_purpose}}",
    "{{sub_process_general_concepts}}",
    "{{l4_normalized_text}}",
    "{{exceptions_and_troubleshooting}}",
    "{{Appendix}}",
}
FAILURE_BUSINESS_PLACEHOLDERS = {
    "{{introduction_purpose}}",
    "{{failure_reason}}",
    "{{sub_process_general_concepts}}",
}
BUSINESS_PLACEHOLDERS = SUCCESS_BUSINESS_PLACEHOLDERS | FAILURE_BUSINESS_PLACEHOLDERS
TOKEN_PATTERN = re.compile(r"\{\{[^{}\s]+\}\}")

SCENARIOS = [
    pytest.param(
        "single_l4",
        Path("artifacts/normalized_l4_generation/single_l4"),
        1,
        False,
        id="single_l4_zfin60",
    ),
    pytest.param(
        "multi_l4",
        Path("artifacts/normalized_l4_generation/multi_l4/clearing_job_aids"),
        4,
        False,
        id="multi_l4_clearing",
    ),
    pytest.param(
        "training_reference",
        Path("artifacts/normalized_l4_generation/training_reference/a100_slide_deck"),
        2,
        False,
        id="training_reference_a100",
    ),
    pytest.param(
        "workshop_weak_source",
        Path("artifacts/normalized_l4_generation/workshop_weak_source/bsr_control_2_crp_process"),
        1,
        True,
        id="workshop_weak_source_failure",
    ),
]


@pytest.mark.parametrize(
    ("scenario", "input_dir", "expected_docx_count", "failure_expected"),
    SCENARIOS,
)
def test_docx_template_rendering_scenarios(
    scenario: str,
    input_dir: Path,
    expected_docx_count: int,
    failure_expected: bool,
    tmp_path: Path,
) -> None:
    result = render_l4_text_documents(
        input_artifact_dir=str(input_dir),
        output_artifact_dir=str(tmp_path / scenario),
    )

    assert result["generated_docx_count"] == expected_docx_count
    assert result["failure_docx_generated"] is failure_expected
    assert Path(result["manifest_path"]).exists()
    assert Path(result["diagnostics_path"]).exists()
    assert len(list((tmp_path / scenario).glob("*.docx"))) == expected_docx_count
    assert all(
        document["render_smoke_status"] == "passed"
        for document in result["generated_documents"]
    )

    for entry in result["generated_documents"]:
        output_path = Path(entry["output_docx_path"])
        text = _document_text(output_path)
        assert not any(placeholder in text for placeholder in BUSINESS_PLACEHOLDERS)
        assert entry["rendered_page_count"] and entry["rendered_page_count"] > 0
        if entry["input_json_path"]:
            input_json_path = Path(entry["input_json_path"])
            expected_tokens, inserted_count = _expected_image_tokens_after_insertion(
                input_json_path
            )
            actual_tokens = TOKEN_PATTERN.findall(text)
            for token, count in expected_tokens.items():
                assert actual_tokens.count(token) == count
            for token in _registered_image_tokens(input_json_path) - set(expected_tokens):
                assert token not in actual_tokens
            assert len(Document(output_path).inline_shapes) >= inserted_count
            if expected_tokens:
                assert any("Image source not found" in warning for warning in entry["warnings"])
        else:
            assert output_path.name.startswith("failed_")
            assert "L4 Document Not Generated" in text
            assert "Executable procedural step sequence" in text


def test_single_l4_bold_and_headings_render_structurally(tmp_path: Path) -> None:
    result = render_l4_text_documents(
        input_artifact_dir="artifacts/normalized_l4_generation/single_l4",
        output_artifact_dir=str(tmp_path),
    )
    document = Document(result["generated_documents"][0]["output_docx_path"])

    styles_by_text = {paragraph.text: paragraph.style.name for paragraph in document.paragraphs}
    title_paragraphs = [
        paragraph
        for paragraph in document.paragraphs
        if paragraph.text.strip() == "Execute Business Validation Report ZFIN60"
    ]
    assert len(title_paragraphs) == 1
    assert title_paragraphs[0].style.name == "Headline 1"
    assert not any(
        paragraph.text.strip() == "Execute Business Validation Report ZFIN60"
        and paragraph.style.name == "Heading 2"
        for paragraph in document.paragraphs
    )
    assert styles_by_text["Procedure"] == "Heading 3"
    assert all("**" not in paragraph.text for paragraph in document.paragraphs)
    if "**" in Path(result["generated_documents"][0]["input_json_path"]).read_text():
        assert any(
            run.bold
            for paragraph in document.paragraphs
            for run in paragraph.runs
        )


def test_multi_l4_outputs_are_unique_and_independent(tmp_path: Path) -> None:
    result = render_l4_text_documents(
        input_artifact_dir="artifacts/normalized_l4_generation/multi_l4/clearing_job_aids",
        output_artifact_dir=str(tmp_path),
    )

    names = [Path(entry["output_docx_path"]).name for entry in result["generated_documents"]]
    assert len(names) == len(set(names)) == 4
    assert "Run Automatic Clearing with F.13.docx" in names
    assert "Manually Clear G-L Open Items with F-03.docx" in names

    texts_by_name = {
        Path(entry["output_docx_path"]).name: _document_text(Path(entry["output_docx_path"]))
        for entry in result["generated_documents"]
    }
    assert "Correct Assignment Fields with FB02" not in texts_by_name[
        "Run Automatic Clearing with F.13.docx"
    ]
    assert "Run Automatic Clearing with F.13" not in texts_by_name[
        "Correct Assignment Fields with FB02.docx"
    ]


def test_multi_l4_image_insertion_is_isolated_with_fixture_images(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    source_files = [
        Path(
            "artifacts/normalized_l4_generation/multi_l4/clearing_job_aids/"
            "run_automatic_clearing_with_f_13.normalized_l4.json"
        ),
        Path(
            "artifacts/normalized_l4_generation/multi_l4/clearing_job_aids/"
            "correct_assignment_fields_with_fb02.normalized_l4.json"
        ),
    ]
    image_counts = {
        source.name: _copy_json_with_fixture_images(source, input_dir, image_dir)
        for source in source_files
    }
    shutil.copy2(
        "artifacts/normalized_l4_generation/multi_l4/clearing_job_aids/manifest.json",
        input_dir / "manifest.json",
    )
    shutil.copy2(
        "artifacts/normalized_l4_generation/multi_l4/clearing_job_aids/diagnostics.json",
        input_dir / "diagnostics.json",
    )

    result = render_l4_text_documents(
        input_artifact_dir=str(input_dir),
        output_artifact_dir=str(tmp_path / "output"),
    )

    assert result["generated_docx_count"] == 2
    for entry in result["generated_documents"]:
        source_name = Path(entry["input_json_path"]).name
        output_path = Path(entry["output_docx_path"])
        text = _document_text(output_path)
        assert len(Document(output_path).inline_shapes) == image_counts[source_name]
        assert not any(
            token in text for token in _registered_image_tokens(Path(entry["input_json_path"]))
        )
        assert not any("Image source not found" in warning for warning in entry["warnings"])


def _document_text(path: Path) -> str:
    document = Document(path)
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.extend(paragraph.text for paragraph in cell.paragraphs)
    return "\n".join(parts)


def _expected_image_tokens_after_insertion(input_json_path: Path) -> tuple[dict[str, int], int]:
    normalized_document = load_normalized_l4_document(input_json_path)
    counts: dict[str, int] = {}
    inserted_count = 0
    for image_item in normalized_document.l4_information.images.values():
        if resolve_image_path(
            image_item=image_item,
            normalized_document=normalized_document,
            normalized_json_path=input_json_path,
        ):
            inserted_count += 1
        else:
            counts[image_item.placeholder] = 1
    return counts, inserted_count


def _registered_image_tokens(input_json_path: Path) -> set[str]:
    data = json.loads(input_json_path.read_text())
    return {
        image_item["placeholder"]
        for image_item in data["l4_information"]["images"].values()
    }


def _copy_json_with_fixture_images(
    source_path: Path,
    input_dir: Path,
    image_dir: Path,
) -> int:
    data = json.loads(source_path.read_text())
    for index, (image_id, image_item) in enumerate(
        sorted(data["l4_information"]["images"].items())
    ):
        image_path = image_dir / f"{source_path.stem}_{image_id}.png"
        Image.new("RGB", (640 + index * 20, 240), color=(40 + index * 20, 120, 170)).save(
            image_path
        )
        image_item["path"] = str(image_path)
    (input_dir / source_path.name).write_text(json.dumps(data, indent=2) + "\n")
    return len(data["l4_information"]["images"])
