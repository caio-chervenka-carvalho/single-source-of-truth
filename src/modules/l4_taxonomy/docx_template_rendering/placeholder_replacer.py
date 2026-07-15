"""Run-safe placeholder discovery and replacement for Word documents."""

from __future__ import annotations

from dataclasses import dataclass

from docx.document import Document as DocxDocument
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph

from .text_parser import ParsedTextBlock, TextSegment

SUCCESS_PLACEHOLDERS = {
    "{{l4_title}}": "l4_title",
    "{{introduction_purpose}}": "introduction_purpose",
    "{{sub_process_general_concepts}}": "sub_process_general_concepts",
    "{{l4_normalized_text}}": "l4_normalized_text",
    "{{exceptions_and_troubleshooting}}": "exceptions_and_troubleshooting",
    "{{Appendix}}": "appendix",
}
FAILURE_PLACEHOLDERS = {
    "{{introduction_purpose}}": "introduction_purpose",
    "{{failure_reason}}": "failure_reason",
    "{{sub_process_general_concepts}}": "sub_process_general_concepts",
}
APPROVED_PLACEHOLDERS = SUCCESS_PLACEHOLDERS


@dataclass(frozen=True)
class PlaceholderOccurrence:
    """One visible placeholder occurrence in a Word paragraph."""

    placeholder: str
    paragraph: Paragraph
    location: str
    split_across_runs: bool
    paragraph_text: str
    run_texts: tuple[str, ...]


def available_paragraph_styles(document: DocxDocument) -> set[str]:
    """Return paragraph style names available in a template document."""

    return {style.name for style in document.styles if getattr(style, "type", None) == 1}


def find_placeholder_occurrences(
    document: DocxDocument,
    placeholders: set[str] | None = None,
) -> list[PlaceholderOccurrence]:
    """Find exact placeholder strings in body paragraphs and table cells."""

    target_placeholders = placeholders or set(APPROVED_PLACEHOLDERS)
    occurrences: list[PlaceholderOccurrence] = []
    for location, paragraph in iter_body_paragraphs(document):
        paragraph_text = paragraph.text
        if "{{" not in paragraph_text or "}}" not in paragraph_text:
            continue
        run_texts = tuple(run.text for run in paragraph.runs)
        for placeholder in target_placeholders:
            count = paragraph_text.count(placeholder)
            for _ in range(count):
                occurrences.append(
                    PlaceholderOccurrence(
                        placeholder=placeholder,
                        paragraph=paragraph,
                        location=location,
                        split_across_runs=placeholder not in run_texts,
                        paragraph_text=paragraph_text,
                        run_texts=run_texts,
                    )
                )
    return occurrences


def iter_body_paragraphs(document: DocxDocument) -> list[tuple[str, Paragraph]]:
    """Return document-body paragraphs, including table-cell paragraphs."""

    paragraphs: list[tuple[str, Paragraph]] = []
    for index, paragraph in enumerate(document.paragraphs):
        paragraphs.append((f"body.paragraph[{index}]", paragraph))
    for table_index, table in enumerate(document.tables):
        for row_index, row in enumerate(table.rows):
            for cell_index, cell in enumerate(row.cells):
                for paragraph_index, paragraph in enumerate(cell.paragraphs):
                    paragraphs.append(
                        (
                            (
                                f"body.table[{table_index}].row[{row_index}]"
                                f".cell[{cell_index}].paragraph[{paragraph_index}]"
                            ),
                            paragraph,
                        )
                    )
    return paragraphs


def replace_placeholders(
    *,
    document: DocxDocument,
    replacements: dict[str, tuple[ParsedTextBlock, ...]],
) -> list[str]:
    """Replace approved placeholders with parsed text blocks."""

    warnings: list[str] = []
    for placeholder, blocks in replacements.items():
        occurrences = [
            occurrence
            for occurrence in find_placeholder_occurrences(document, {placeholder})
            if occurrence.placeholder == placeholder
        ]
        if len(occurrences) != 1:
            warnings.append(
                f"Placeholder {placeholder} expected once during replacement; "
                f"found {len(occurrences)}."
            )
            continue
        occurrence = occurrences[0]
        paragraph_text = occurrence.paragraph.text
        before, matched, after = paragraph_text.partition(placeholder)
        if not matched:
            warnings.append(f"Placeholder {placeholder} disappeared before replacement.")
            continue
        adjusted_blocks = blocks
        if before or after:
            warnings.append(
                f"Placeholder {placeholder} had surrounding text in {occurrence.location}; "
                "surrounding text was preserved with direct formatting."
            )
            adjusted_blocks = _preserve_surrounding_text(
                blocks=blocks,
                before=before,
                after=after,
            )
        _replace_paragraph_with_blocks(occurrence.paragraph, adjusted_blocks)
    return warnings


def replace_inline_text_placeholder(
    *,
    document: DocxDocument,
    placeholder: str,
    replacement_text: str,
) -> list[str]:
    """Replace one inline placeholder while preserving the template paragraph."""

    warnings: list[str] = []
    occurrences = [
        occurrence
        for occurrence in find_placeholder_occurrences(document, {placeholder})
        if occurrence.placeholder == placeholder
    ]
    if len(occurrences) != 1:
        warnings.append(
            f"Placeholder {placeholder} expected once during inline replacement; "
            f"found {len(occurrences)}."
        )
        return warnings

    occurrence = occurrences[0]
    paragraph_text = occurrence.paragraph.text
    before, matched, after = paragraph_text.partition(placeholder)
    if not matched:
        warnings.append(f"Placeholder {placeholder} disappeared before inline replacement.")
        return warnings

    _replace_paragraph_text_preserving_first_run(
        occurrence.paragraph,
        before + replacement_text + after,
    )
    return warnings


def _replace_paragraph_with_blocks(
    paragraph: Paragraph,
    blocks: tuple[ParsedTextBlock, ...],
) -> None:
    for block in blocks:
        new_p = OxmlElement("w:p")
        paragraph._p.addprevious(new_p)
        new_paragraph = Paragraph(new_p, paragraph._parent)
        _set_style(new_paragraph, block.style_name)
        for segment in block.segments or (TextSegment(block.text),):
            run = new_paragraph.add_run(segment.text)
            if segment.bold:
                run.bold = True
    paragraph._p.getparent().remove(paragraph._p)


def _replace_paragraph_text_preserving_first_run(
    paragraph: Paragraph,
    text: str,
) -> None:
    if paragraph.runs:
        paragraph.runs[0].text = text
        for run in paragraph.runs[1:]:
            run.text = ""
        return
    paragraph.add_run(text)


def _set_style(paragraph: Paragraph, style_name: str) -> None:
    try:
        paragraph.style = style_name
    except KeyError:
        paragraph.style = "Normal"


def _preserve_surrounding_text(
    *,
    blocks: tuple[ParsedTextBlock, ...],
    before: str,
    after: str,
) -> tuple[ParsedTextBlock, ...]:
    if not blocks:
        return blocks
    adjusted = list(blocks)
    first = adjusted[0]
    first_segments = (TextSegment(before), *first.segments) if before else first.segments
    adjusted[0] = ParsedTextBlock(
        text=before + first.text,
        style_name=first.style_name,
        segments=first_segments,
        source_line=first.source_line,
        block_type=first.block_type,
    )

    last = adjusted[-1]
    last_segments = (*last.segments, TextSegment(after)) if after else last.segments
    adjusted[-1] = ParsedTextBlock(
        text=last.text + after,
        style_name=last.style_name,
        segments=last_segments,
        source_line=last.source_line,
        block_type=last.block_type,
    )
    return tuple(adjusted)
