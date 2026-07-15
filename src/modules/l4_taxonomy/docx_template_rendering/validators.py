"""Validation helpers for DOCX template rendering."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from docx import Document
from docx.document import Document as DocxDocument
from pydantic import ValidationError

from ..contracts.normalized_l4_generation import NormalizedL4Document
from .exceptions import (
    DocxTemplateRenderingInputError,
    DocxTemplateRenderingSaveError,
    DocxTemplateRenderingValidationError,
)
from .placeholder_replacer import APPROVED_PLACEHOLDERS, find_placeholder_occurrences

PLACEHOLDER_TOKEN_PATTERN = re.compile(r"\{\{[^{}\s]+\}\}")


def load_template_document(template_path: Path) -> DocxDocument:
    """Load a Word template and fail with a domain-specific error."""

    if not template_path.exists():
        raise DocxTemplateRenderingInputError(f"Template does not exist: {template_path}")
    if not template_path.is_file():
        raise DocxTemplateRenderingInputError(f"Template path is not a file: {template_path}")
    try:
        return Document(template_path)
    except Exception as exc:  # pragma: no cover - corrupted docx path
        raise DocxTemplateRenderingInputError(
            f"Template could not be opened as DOCX: {template_path}"
        ) from exc


def validate_template_placeholders(
    document: DocxDocument,
    placeholders: dict[str, str] | None = None,
) -> list[str]:
    """Require every approved body placeholder exactly once."""

    expected_placeholders = placeholders or APPROVED_PLACEHOLDERS
    warnings: list[str] = []
    occurrences = find_placeholder_occurrences(document, set(expected_placeholders))
    counts = Counter(occurrence.placeholder for occurrence in occurrences)
    errors: list[str] = []
    for placeholder in expected_placeholders:
        count = counts.get(placeholder, 0)
        if count != 1:
            errors.append(f"{placeholder} expected exactly once; found {count}.")
    if errors:
        raise DocxTemplateRenderingInputError("Invalid template placeholders: " + "; ".join(errors))

    for occurrence in occurrences:
        if occurrence.split_across_runs:
            warnings.append(
                f"{occurrence.placeholder} is split across runs at {occurrence.location}."
            )
    return warnings


def load_normalized_l4_document(path: Path) -> NormalizedL4Document:
    """Load and validate one normalized L4 JSON artifact."""

    if not path.exists():
        raise DocxTemplateRenderingInputError(f"Normalized L4 JSON not found: {path}")
    try:
        return NormalizedL4Document.model_validate_json(path.read_text())
    except ValidationError as exc:
        raise DocxTemplateRenderingInputError(
            f"Normalized L4 JSON does not match the approved contract: {path}"
        ) from exc
    except Exception as exc:
        raise DocxTemplateRenderingInputError(
            f"Normalized L4 JSON could not be read: {path}"
        ) from exc


def validate_normalized_l4_required_text(document: NormalizedL4Document) -> None:
    """Validate text fields needed by the template mapping."""

    errors: list[str] = []
    if not document.l4_title.strip():
        errors.append("l4_title is required.")
    section_texts = replacement_texts_from_document(document)
    for section_name, value in section_texts.items():
        if not isinstance(value, str):
            errors.append(f"{section_name} must resolve to a string.")
        elif not value.strip():
            errors.append(f"{section_name} normalized_text is empty.")
    if errors:
        raise DocxTemplateRenderingInputError("; ".join(errors))


def replacement_texts_from_document(document: NormalizedL4Document) -> dict[str, str]:
    """Map approved template sections to normalized L4 text."""

    return {
        "l4_title": document.l4_title,
        "introduction_purpose": (
            document.support_information.introduction_purpose.normalized_text
        ),
        "sub_process_general_concepts": (
            document.support_information.sub_process_general_concepts.normalized_text
        ),
        "l4_normalized_text": document.l4_information.normalized_text,
        "exceptions_and_troubleshooting": (
            document.support_information.exceptions_and_troubleshooting.normalized_text
        ),
        "appendix": document.support_information.appendix.normalized_text,
    }


def validate_generated_docx(
    *,
    docx_path: Path,
    expected_remaining_tokens: Counter[str],
    expected_text_fragments: list[str],
    approved_placeholders: set[str] | None = None,
    failure_document: bool = False,
) -> DocxDocument:
    """Reopen and structurally validate one generated DOCX."""

    if not docx_path.exists():
        raise DocxTemplateRenderingSaveError(f"DOCX output was not created: {docx_path}")
    try:
        document = Document(docx_path)
    except Exception as exc:
        raise DocxTemplateRenderingSaveError(
            f"DOCX output could not be reopened: {docx_path}"
        ) from exc

    body_text = document_body_text(document)
    errors: list[str] = []
    approved = approved_placeholders or set(APPROVED_PLACEHOLDERS)
    for placeholder in approved:
        if placeholder in body_text:
            errors.append(f"Approved placeholder remains in DOCX: {placeholder}")

    remaining_tokens = Counter(find_placeholder_tokens(body_text))
    for token, count in expected_remaining_tokens.items():
        if remaining_tokens[token] != count:
            errors.append(
                f"Placeholder token {token} expected {count} occurrence(s), "
                f"found {remaining_tokens[token]}."
            )

    unexpected_removed = {
        token
        for token in expected_remaining_tokens
        if token not in APPROVED_PLACEHOLDERS and remaining_tokens[token] == 0
    }
    if unexpected_removed:
        errors.append(
            "Unexpected placeholder token(s) removed: "
            + ", ".join(sorted(unexpected_removed))
        )

    for fragment in expected_text_fragments:
        if fragment and fragment not in body_text:
            errors.append(f"Expected rendered text fragment missing: {fragment!r}")

    if failure_document and not docx_path.name.startswith("failed_"):
        errors.append("Failure DOCX filename must begin with failed_.")

    if errors:
        raise DocxTemplateRenderingValidationError("; ".join(errors))
    return document


def document_body_text(document: DocxDocument) -> str:
    """Extract visible body/table text for structural validation."""

    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.extend(paragraph.text for paragraph in cell.paragraphs)
    return "\n".join(parts)


def find_placeholder_tokens(text: str) -> list[str]:
    """Find literal {{...}} tokens in text."""

    return PLACEHOLDER_TOKEN_PATTERN.findall(text)


def expected_remaining_tokens_from_texts(section_texts: dict[str, str]) -> Counter[str]:
    """Return non-business placeholders expected to remain after rendering."""

    tokens: Counter[str] = Counter()
    for text in section_texts.values():
        for token in find_placeholder_tokens(text):
            if token not in APPROVED_PLACEHOLDERS:
                tokens[token] += 1
    return tokens


def expected_text_fragments_from_texts(section_texts: dict[str, str]) -> list[str]:
    """Select stable fragments that should survive formatting transformation."""

    fragments: list[str] = []
    for text in section_texts.values():
        for line in text.splitlines():
            fragment = _rendered_line_fragment(line)
            if fragment:
                fragments.append(fragment)
                break
    return fragments


def _rendered_line_fragment(line: str) -> str:
    value = line.strip()
    if not value:
        return ""
    if value.startswith("#"):
        marker, _, remainder = value.partition(" ")
        if marker and set(marker) == {"#"} and remainder:
            value = remainder.strip()
    bullet_match = re.match(r"^[-*•]\s+(.+)$", value)
    if bullet_match is not None:
        value = bullet_match.group(1).strip()
    value = value.replace("**", "")
    if len(value) > 120:
        value = value[:120].rstrip()
    return value
