"""Deterministic parsing for normalized L4 text insertion."""

from __future__ import annotations

import re
from dataclasses import dataclass

L4_NORMALIZED_TEXT_SECTION = "l4_normalized_text"
PARAGRAPH_STYLE_CANDIDATES = ("Paragraph Text", "Body Text", "Normal")
BULLET_STYLE_CANDIDATES = ("Bullet List", "List Bullet", "List Paragraph")
HEADING_STYLE_BY_MARKER_COUNT = {
    1: "Heading 2",
    2: "Heading 3",
    3: "Heading 4",
    4: "Heading 5",
}

HEADING_PATTERN = re.compile(r"^\s{0,3}(?P<markers>#{1,6})\s+(?P<title>.+?)\s*$")
BULLET_PATTERN = re.compile(r"^\s*(?P<marker>[-*•])\s+(?P<text>.+?)\s*$")


@dataclass(frozen=True)
class TextSegment:
    """One text run segment with deterministic direct formatting."""

    text: str
    bold: bool = False


@dataclass(frozen=True)
class ParsedTextBlock:
    """One paragraph-like block to insert into the Word template."""

    text: str
    style_name: str
    segments: tuple[TextSegment, ...]
    source_line: str
    block_type: str


@dataclass(frozen=True)
class ParsedSectionText:
    """Parsed text blocks and non-fatal formatting warnings."""

    blocks: tuple[ParsedTextBlock, ...]
    warnings: tuple[str, ...]


def parse_section_text(
    *,
    section_name: str,
    text: str,
    available_styles: set[str],
    suppress_initial_heading_text: str | None = None,
) -> ParsedSectionText:
    """Parse the supported lightweight formatting subset into Word-ready blocks."""

    paragraph_style = _first_available_style(available_styles, PARAGRAPH_STYLE_CANDIDATES)
    bullet_style = _first_available_style(available_styles, BULLET_STYLE_CANDIDATES)
    blocks: list[ParsedTextBlock] = []
    warnings: list[str] = []
    first_nonblank_seen = False

    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            blocks.append(
                ParsedTextBlock(
                    text="",
                    style_name=paragraph_style,
                    segments=(),
                    source_line=line,
                    block_type="blank",
                )
            )
            continue

        is_first_nonblank = not first_nonblank_seen
        first_nonblank_seen = True

        if section_name == L4_NORMALIZED_TEXT_SECTION:
            heading_match = HEADING_PATTERN.match(line)
            if heading_match is not None:
                marker_count = len(heading_match.group("markers"))
                heading_text = heading_match.group("title").strip()
                if is_first_nonblank and _same_heading_text(
                    heading_text,
                    suppress_initial_heading_text,
                ):
                    continue
                style_name = _heading_style(marker_count, available_styles, warnings)
                segments, bold_warnings = parse_bold_segments(
                    heading_text,
                    section_name=section_name,
                    line_number=line_number,
                )
                warnings.extend(bold_warnings)
                blocks.append(
                    ParsedTextBlock(
                        text=heading_text,
                        style_name=style_name,
                        segments=tuple(segments),
                        source_line=line,
                        block_type="heading",
                    )
                )
                continue

        bullet_match = BULLET_PATTERN.match(line)
        if bullet_match is not None and bullet_style is not None:
            bullet_text = bullet_match.group("text").strip()
            segments, bold_warnings = parse_bold_segments(
                bullet_text,
                section_name=section_name,
                line_number=line_number,
            )
            warnings.extend(bold_warnings)
            blocks.append(
                ParsedTextBlock(
                    text=bullet_text,
                    style_name=bullet_style,
                    segments=tuple(segments),
                    source_line=line,
                    block_type="bullet",
                )
            )
            continue

        paragraph_text = line.strip()
        segments, bold_warnings = parse_bold_segments(
            paragraph_text,
            section_name=section_name,
            line_number=line_number,
        )
        warnings.extend(bold_warnings)
        blocks.append(
            ParsedTextBlock(
                text=paragraph_text,
                style_name=paragraph_style,
                segments=tuple(segments),
                source_line=line,
                block_type="paragraph",
            )
        )

    if not blocks:
        blocks.append(
            ParsedTextBlock(
                text="",
                style_name=paragraph_style,
                segments=(),
                source_line="",
                block_type="blank",
            )
        )
    return ParsedSectionText(blocks=tuple(blocks), warnings=tuple(warnings))


def _same_heading_text(value: str, expected: str | None) -> bool:
    if not expected:
        return False
    return _normalize_heading_text(value) == _normalize_heading_text(expected)


def _normalize_heading_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("**", "").strip()).casefold()


def parse_bold_segments(
    text: str,
    *,
    section_name: str = "text",
    line_number: int = 1,
) -> tuple[list[TextSegment], list[str]]:
    """Parse paired double-asterisk bold markers without a Markdown dependency."""

    marker_count = text.count("**")
    if marker_count % 2:
        return (
            [TextSegment(text=text)],
            [
                (
                    f"Unmatched bold marker preserved in {section_name} "
                    f"line {line_number}."
                )
            ],
        )

    segments: list[TextSegment] = []
    index = 0
    bold = False
    while index < len(text):
        marker_index = text.find("**", index)
        if marker_index == -1:
            _append_segment(segments, text[index:], bold)
            break
        _append_segment(segments, text[index:marker_index], bold)
        bold = not bold
        index = marker_index + 2

    if not segments:
        segments.append(TextSegment(text=""))
    return segments, []


def _append_segment(segments: list[TextSegment], value: str, bold: bool) -> None:
    if value == "":
        return
    if segments and segments[-1].bold == bold:
        segments[-1] = TextSegment(text=segments[-1].text + value, bold=bold)
        return
    segments.append(TextSegment(text=value, bold=bold))


def _first_available_style(
    available_styles: set[str],
    candidates: tuple[str, ...],
) -> str:
    for style_name in candidates:
        if style_name in available_styles:
            return style_name
    return "Normal"


def _heading_style(
    marker_count: int,
    available_styles: set[str],
    warnings: list[str],
) -> str:
    preferred = HEADING_STYLE_BY_MARKER_COUNT.get(marker_count, "Heading 5")
    if preferred in available_styles:
        return preferred
    for fallback in ("Heading 4", "Heading 3", "Heading 2", "Topic Name", "Normal"):
        if fallback in available_styles:
            warnings.append(
                f"{preferred} is not available in the template; used {fallback} instead."
            )
            return fallback
    return "Normal"
