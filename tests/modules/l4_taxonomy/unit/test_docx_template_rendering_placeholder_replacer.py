"""Placeholder replacement tests for deterministic DOCX template rendering."""

from __future__ import annotations

from pathlib import Path

from docx import Document

from modules.l4_taxonomy.docx_template_rendering.placeholder_replacer import (
    FAILURE_PLACEHOLDERS,
    SUCCESS_PLACEHOLDERS,
    find_placeholder_occurrences,
    replace_inline_text_placeholder,
    replace_placeholders,
)
from modules.l4_taxonomy.docx_template_rendering.text_parser import parse_section_text
from modules.l4_taxonomy.docx_template_rendering.validators import (
    load_template_document,
    validate_template_placeholders,
)

TEMPLATE_PATH = Path("src/modules/l4_taxonomy/template/level_4_taxonomy_template.docx")
FAILURE_TEMPLATE_PATH = Path(
    "src/modules/l4_taxonomy/template/failed_level_4_taxonomy_template.docx"
)


def test_template_contains_all_approved_placeholders_once() -> None:
    document = load_template_document(TEMPLATE_PATH)

    warnings = validate_template_placeholders(document)
    occurrences = find_placeholder_occurrences(document)

    assert len(occurrences) == len(SUCCESS_PLACEHOLDERS)
    assert "{{l4_title}}" in {occurrence.placeholder for occurrence in occurrences}
    assert "{{Appendix}} is split across runs at body.paragraph[15]." in warnings


def test_failure_template_contains_failure_placeholders_once() -> None:
    document = load_template_document(FAILURE_TEMPLATE_PATH)

    warnings = validate_template_placeholders(document, FAILURE_PLACEHOLDERS)
    occurrences = find_placeholder_occurrences(document, set(FAILURE_PLACEHOLDERS))

    assert len(occurrences) == len(FAILURE_PLACEHOLDERS)
    assert "{{failure_reason}} is split across runs at body.paragraph[6]." in warnings


def test_inline_title_placeholder_preserves_template_paragraph_style() -> None:
    document = Document()
    paragraph = document.add_paragraph("{{l4_title}}")
    paragraph.style = "Title"

    warnings = replace_inline_text_placeholder(
        document=document,
        placeholder="{{l4_title}}",
        replacement_text="Execute Business Validation Report ZFIN60",
    )

    assert warnings == []
    assert paragraph.text == "Execute Business Validation Report ZFIN60"
    assert paragraph.style.name == "Title"


def test_split_run_placeholder_is_replaced_with_bold_runs() -> None:
    document = Document()
    paragraph = document.add_paragraph()
    paragraph.add_run("{{")
    paragraph.add_run("Appendix")
    paragraph.add_run("}}")
    parsed = parse_section_text(
        section_name="appendix",
        text="This is **important** text.\n{{image_025}}",
        available_styles={"Normal"},
    )

    warnings = replace_placeholders(
        document=document,
        replacements={"{{Appendix}}": parsed.blocks},
    )

    assert warnings == []
    assert "{{Appendix}}" not in "\n".join(p.text for p in document.paragraphs)
    assert document.paragraphs[0].text == "This is important text."
    assert [(run.text, run.bold) for run in document.paragraphs[0].runs] == [
        ("This is ", None),
        ("important", True),
        (" text.", None),
    ]
    assert document.paragraphs[1].text == "{{image_025}}"
