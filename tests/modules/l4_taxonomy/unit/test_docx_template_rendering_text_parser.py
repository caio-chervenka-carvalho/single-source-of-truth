"""Text parser tests for deterministic DOCX template rendering."""

from __future__ import annotations

from modules.l4_taxonomy.docx_template_rendering.text_parser import (
    parse_bold_segments,
    parse_section_text,
)

STYLE_NAMES = {"Normal", "Paragraph Text", "Bullet List", "Heading 2", "Heading 3", "Heading 4"}


def test_bold_span_is_parsed_without_visible_markers() -> None:
    segments, warnings = parse_bold_segments("This is **important** text.")

    assert warnings == []
    assert [(segment.text, segment.bold) for segment in segments] == [
        ("This is ", False),
        ("important", True),
        (" text.", False),
    ]


def test_multiple_bold_spans_are_parsed() -> None:
    segments, warnings = parse_bold_segments("**Bold start** and **bold end**")

    assert warnings == []
    assert [(segment.text, segment.bold) for segment in segments] == [
        ("Bold start", True),
        (" and ", False),
        ("bold end", True),
    ]


def test_unmatched_bold_marker_is_preserved_with_warning() -> None:
    text = "This contains **an unmatched marker"

    segments, warnings = parse_bold_segments(text, section_name="sample", line_number=4)

    assert [(segment.text, segment.bold) for segment in segments] == [(text, False)]
    assert warnings == ["Unmatched bold marker preserved in sample line 4."]


def test_l4_heading_markers_map_to_template_heading_styles() -> None:
    parsed = parse_section_text(
        section_name="l4_normalized_text",
        text="# Main L4 Action\n## Procedure\n### Validation",
        available_styles=STYLE_NAMES,
    )

    assert [(block.text, block.style_name, block.block_type) for block in parsed.blocks] == [
        ("Main L4 Action", "Heading 2", "heading"),
        ("Procedure", "Heading 3", "heading"),
        ("Validation", "Heading 4", "heading"),
    ]


def test_first_l4_heading_matching_title_can_be_suppressed() -> None:
    parsed = parse_section_text(
        section_name="l4_normalized_text",
        text="# Execute Business Validation Report ZFIN60\n\n## Procedure\n1. Run it.",
        available_styles=STYLE_NAMES,
        suppress_initial_heading_text="Execute Business Validation Report ZFIN60",
    )

    assert "Execute Business Validation Report ZFIN60" not in [
        block.text for block in parsed.blocks
    ]
    assert ("Procedure", "Heading 3", "heading") in [
        (block.text, block.style_name, block.block_type) for block in parsed.blocks
    ]


def test_nonmatching_first_l4_heading_is_preserved() -> None:
    parsed = parse_section_text(
        section_name="l4_normalized_text",
        text="# A Different Heading\n1. Run it.",
        available_styles=STYLE_NAMES,
        suppress_initial_heading_text="Execute Business Validation Report ZFIN60",
    )

    assert parsed.blocks[0].text == "A Different Heading"


def test_combined_numbered_bold_and_image_placeholder_content() -> None:
    parsed = parse_section_text(
        section_name="l4_normalized_text",
        text="2. Select **Charge off difference**.\n\n{{image_025}}",
        available_styles=STYLE_NAMES,
    )

    assert parsed.blocks[0].style_name == "Paragraph Text"
    assert [(segment.text, segment.bold) for segment in parsed.blocks[0].segments] == [
        ("2. Select ", False),
        ("Charge off difference", True),
        (".", False),
    ]
    assert parsed.blocks[1].block_type == "blank"
    assert parsed.blocks[2].text == "{{image_025}}"
    assert parsed.blocks[2].style_name == "Paragraph Text"
