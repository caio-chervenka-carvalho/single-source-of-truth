"""Image replacement tests for DOCX template rendering."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from PIL import Image

from modules.l4_taxonomy.contracts.normalized_l4_generation import NormalizedL4Document
from modules.l4_taxonomy.docx_template_rendering.image_replacer import insert_l4_images

SOURCE_JSON = Path(
    "artifacts/normalized_l4_generation/single_l4/"
    "execute_business_validation_report_zfin60.normalized_l4.json"
)


def test_image_placeholder_is_replaced_and_sized_to_printable_width(tmp_path: Path) -> None:
    image_path = _write_image(tmp_path / "wide.png", size=(2000, 500))
    normalized_document = _normalized_document_with_one_image(
        image_path=image_path,
        placeholder="{{image_009}}",
    )
    document = Document()
    paragraph = document.add_paragraph("Visual checkpoint: {{image_009}}")

    result = insert_l4_images(
        document=document,
        normalized_document=normalized_document,
        normalized_json_path=tmp_path / "sample.normalized_l4.json",
    )

    printable_width = (
        document.sections[0].page_width
        - document.sections[0].left_margin
        - document.sections[0].right_margin
    )
    assert result.warnings == ()
    assert result.inserted_placeholders == ("{{image_009}}",)
    assert "{{image_009}}" not in paragraph.text
    assert paragraph.text == "Visual checkpoint: "
    assert len(document.inline_shapes) == 1
    assert document.inline_shapes[0].width <= printable_width


def test_missing_image_placeholder_remains_with_warning(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.png"
    normalized_document = _normalized_document_with_one_image(
        image_path=missing_path,
        placeholder="{{image_009}}",
    )
    document = Document()
    document.add_paragraph("{{image_009}}")

    result = insert_l4_images(
        document=document,
        normalized_document=normalized_document,
        normalized_json_path=tmp_path / "sample.normalized_l4.json",
    )

    assert result.inserted_placeholders == ()
    assert result.failed_placeholders == ("{{image_009}}",)
    assert "Image source not found for {{image_009}}" in result.warnings[0]
    assert document.paragraphs[0].text == "{{image_009}}"
    assert len(document.inline_shapes) == 0


def test_corrupt_image_placeholder_remains_with_warning(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_text("not an image")
    normalized_document = _normalized_document_with_one_image(
        image_path=corrupt_path,
        placeholder="{{image_009}}",
    )
    document = Document()
    document.add_paragraph("{{image_009}}")

    result = insert_l4_images(
        document=document,
        normalized_document=normalized_document,
        normalized_json_path=tmp_path / "sample.normalized_l4.json",
    )

    assert result.inserted_placeholders == ()
    assert result.failed_placeholders == ("{{image_009}}",)
    assert "Image source could not be inserted for {{image_009}}" in result.warnings[0]
    assert document.paragraphs[0].text == "{{image_009}}"
    assert len(document.inline_shapes) == 0


def _normalized_document_with_one_image(
    *,
    image_path: Path,
    placeholder: str,
) -> NormalizedL4Document:
    data = json.loads(SOURCE_JSON.read_text())
    image_id = placeholder.strip("{}")
    image_item = data["l4_information"]["images"][image_id]
    image_item["path"] = str(image_path)
    data["l4_information"]["normalized_text"] = placeholder
    data["l4_information"]["images"] = {image_id: image_item}
    data["traceability"]["image_placements"] = {
        image_id: data["traceability"]["image_placements"][image_id]
    }
    return NormalizedL4Document.model_validate(data)


def _write_image(path: Path, *, size: tuple[int, int]) -> Path:
    image = Image.new("RGB", size, color=(60, 130, 190))
    image.save(path, dpi=(96, 96))
    return path
