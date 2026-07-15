"""Deterministic signal extraction for L4 candidate detection."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..contracts.l4_candidate_detection import DocumentRole, SourceFileType
from ..source_document_role_classification.models import (
    EstimatedL4Cardinality,
    SourceDocumentRoleClassificationResult,
)

PAGE_MARKER_PATTERN = re.compile(r"^--- PAGE (?P<page>\d+) ---\s*$", re.MULTILINE)
NUMBERED_STEP_PATTERN = re.compile(r"(?im)^\s*(?:\d+[.)]|step\s+\d+\b)")
BULLET_PATTERN = re.compile(r"(?m)^\s*(?:[-*•]|\u2022|[a-z]\)|•)\s+")
SYSTEM_REFERENCE_PATTERN = re.compile(
    r"\b(?:[A-Z]{1,5}[.-]\d{1,4}|[A-Z]{1,6}\d{1,4}|Z[A-Z0-9]{3,})\b"
)

PROCEDURAL_VERBS = (
    "access",
    "change",
    "check",
    "clear",
    "click",
    "complete",
    "double click",
    "enter",
    "execute",
    "filter",
    "go into",
    "login",
    "log in",
    "navigate",
    "post",
    "review",
    "run",
    "save",
    "select",
    "tick",
    "validate",
)
TRAINING_INDICATORS = (
    "agenda",
    "cascade training",
    "course",
    "demo",
    "exercise",
    "ground rules",
    "learning",
    "module",
    "objectives",
    "participants",
    "practice",
    "presentation",
    "q&a",
    "session",
    "trainer",
    "training",
)
WORKSHOP_INDICATORS = (
    "action plan",
    "collaboration",
    "contribution points",
    "discussion",
    "process contribution",
    "q&a",
    "stakeholder",
    "workshop",
)
CONCEPTUAL_INDICATORS = (
    "analysis",
    "analytical review",
    "concept",
    "control",
    "framework",
    "information about",
    "objective of",
    "overview",
    "policy",
    "responsibilities",
    "sections",
    "threshold",
)


class CandidateDetectionSignalModel(BaseModel):
    """Base model for deterministic candidate-detection signals."""

    model_config = ConfigDict(extra="forbid")


class PageSignals(CandidateDetectionSignalModel):
    """Deterministic signals for one extracted page."""

    page_number: int = Field(ge=1)
    text: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    system_references: list[str] = Field(default_factory=list)
    numbered_step_count: int = Field(ge=0)
    bullet_count: int = Field(ge=0)
    procedural_verb_count: int = Field(ge=0)
    screenshot_count: int = Field(ge=0)
    table_count: int = Field(ge=0)
    image_block_count: int = Field(ge=0)
    training_indicator_count: int = Field(ge=0)
    workshop_indicator_count: int = Field(ge=0)
    conceptual_indicator_count: int = Field(ge=0)


class CandidateDetectionSignals(CandidateDetectionSignalModel):
    """Calculated non-AI features used for L4 candidate decisions and fallback."""

    document_id: str
    source_file_name: str
    source_file_type: SourceFileType
    page_count: int = Field(ge=1)
    input_fingerprint: str
    document_role: DocumentRole
    estimated_l4_cardinality: EstimatedL4Cardinality
    pages: list[PageSignals]
    unique_system_references: list[str] = Field(default_factory=list)
    system_reference_pages: dict[str, list[int]] = Field(default_factory=dict)
    procedural_page_count: int = Field(ge=0)
    screenshot_page_count: int = Field(ge=0)
    table_page_count: int = Field(ge=0)
    missing_page_markers: bool
    malformed_payload: bool

    def page_text(self, page_number: int) -> str:
        """Return extracted text for a one-based page number."""

        for page in self.pages:
            if page.page_number == page_number:
                return page.text
        return ""


def extract_candidate_detection_signals(
    *,
    classification: SourceDocumentRoleClassificationResult,
    document_text: str,
    payload: Mapping[str, Any],
    classification_artifact: Mapping[str, Any],
) -> CandidateDetectionSignals:
    """Extract deterministic signals used by the candidate detector."""

    pages = _extract_pages(document_text)
    payload_page_count = _payload_int(payload, "page_count")
    page_count = (
        payload_page_count
        or classification.metadata.page_count
        or max((page.page_number for page in pages), default=1)
    )
    source_file_name = _payload_str(payload, "source_file_name") or classification.source_file_name
    source_file_type = _source_file_type(payload, source_file_name)

    normalized_pages = _pad_missing_pages(pages, page_count)
    reference_pages: dict[str, set[int]] = defaultdict(set)
    for page in normalized_pages:
        for reference in page.system_references:
            reference_pages[_normalize_reference(reference)].add(page.page_number)

    page_fingerprint_payload = {
        "classification": classification_artifact,
        "document_text_sha256": hashlib.sha256(document_text.encode("utf-8")).hexdigest(),
        "payload": payload,
    }
    fingerprint = hashlib.sha256(
        json.dumps(page_fingerprint_payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    return CandidateDetectionSignals(
        document_id=classification.document_id,
        source_file_name=source_file_name,
        source_file_type=source_file_type,
        page_count=page_count,
        input_fingerprint=fingerprint,
        document_role=classification.document_role.primary_role,
        estimated_l4_cardinality=classification.estimated_l4_cardinality,
        pages=normalized_pages,
        unique_system_references=sorted(reference_pages),
        system_reference_pages={
            reference: sorted(pages) for reference, pages in sorted(reference_pages.items())
        },
        procedural_page_count=sum(1 for page in normalized_pages if page.procedural_verb_count),
        screenshot_page_count=sum(1 for page in normalized_pages if page.screenshot_count),
        table_page_count=sum(1 for page in normalized_pages if page.table_count),
        missing_page_markers=len(PAGE_MARKER_PATTERN.findall(document_text)) == 0,
        malformed_payload=not isinstance(payload, Mapping),
    )


def image_for_page(payload: Mapping[str, Any], page_number: int) -> Mapping[str, Any] | None:
    """Return the first extracted image record for a page, if present."""

    images = payload.get("images")
    if not isinstance(images, Sequence) or isinstance(images, (str, bytes)):
        return None
    for image in images:
        if isinstance(image, Mapping) and image.get("page_number") == page_number:
            return image
    return None


def line_for_text(signals: CandidateDetectionSignals, page_number: int, needle: str) -> int | None:
    """Find an approximate source line number for text on a page."""

    lowered = needle.lower()
    for page in signals.pages:
        if page.page_number != page_number:
            continue
        for offset, line in enumerate(page.text.splitlines()):
            if lowered in line.lower():
                return page.line_start + offset
    return None


def _extract_pages(document_text: str) -> list[PageSignals]:
    lines = document_text.splitlines()
    pages: list[tuple[int, int, list[str]]] = []
    current_page = 1
    current_start = 1
    current_lines: list[str] = []
    saw_marker = False

    for line_number, line in enumerate(lines, start=1):
        marker = PAGE_MARKER_PATTERN.match(line.strip())
        if marker:
            saw_marker = True
            if current_lines:
                pages.append((current_page, current_start, current_lines))
            current_page = int(marker.group("page"))
            current_start = line_number + 1
            current_lines = []
            continue
        current_lines.append(line)

    if current_lines or not saw_marker:
        pages.append((current_page, current_start, current_lines))

    return [
        _build_page_signals(page_number, line_start, page_lines)
        for page_number, line_start, page_lines in pages
    ]


def _build_page_signals(
    page_number: int,
    line_start: int,
    page_lines: list[str],
) -> PageSignals:
    text = "\n".join(page_lines)
    lower_text = text.lower()
    system_references = sorted(
        {_normalize_reference(match) for match in SYSTEM_REFERENCE_PATTERN.findall(text)}
    )
    return PageSignals(
        page_number=page_number,
        text=text,
        line_start=line_start,
        line_end=max(line_start, line_start + len(page_lines) - 1),
        system_references=system_references,
        numbered_step_count=len(NUMBERED_STEP_PATTERN.findall(text)),
        bullet_count=len(BULLET_PATTERN.findall(text)),
        procedural_verb_count=_count_terms(lower_text, PROCEDURAL_VERBS),
        screenshot_count=lower_text.count("image type: screenshot"),
        table_count=lower_text.count("image type: table"),
        image_block_count=lower_text.count("[image block]"),
        training_indicator_count=_count_terms(lower_text, TRAINING_INDICATORS),
        workshop_indicator_count=_count_terms(lower_text, WORKSHOP_INDICATORS),
        conceptual_indicator_count=_count_terms(lower_text, CONCEPTUAL_INDICATORS),
    )


def _pad_missing_pages(pages: list[PageSignals], page_count: int) -> list[PageSignals]:
    by_number = {page.page_number: page for page in pages}
    normalized: list[PageSignals] = []
    for page_number in range(1, page_count + 1):
        page = by_number.get(page_number)
        if page is not None:
            normalized.append(page)
            continue
        normalized.append(
            PageSignals(
                page_number=page_number,
                text="",
                line_start=1,
                line_end=1,
                numbered_step_count=0,
                bullet_count=0,
                procedural_verb_count=0,
                screenshot_count=0,
                table_count=0,
                image_block_count=0,
                training_indicator_count=0,
                workshop_indicator_count=0,
                conceptual_indicator_count=0,
            )
        )
    return normalized


def _payload_str(payload: Mapping[str, Any], key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) and value else None


def _payload_int(payload: Mapping[str, Any], key: str) -> int | None:
    value = payload.get(key)
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and value.isdigit():
        parsed = int(value)
        return parsed if parsed > 0 else None
    return None


def _source_file_type(payload: Mapping[str, Any], source_file_name: str) -> SourceFileType:
    file_type = _payload_str(payload, "file_type")
    if file_type:
        return _parse_source_file_type(file_type)
    suffix = source_file_name.rsplit(".", maxsplit=1)[-1] if "." in source_file_name else ""
    return _parse_source_file_type(suffix)


def _parse_source_file_type(value: str) -> SourceFileType:
    try:
        return SourceFileType(value.lower())
    except ValueError:
        return SourceFileType.UNKNOWN


def _count_terms(lower_text: str, terms: tuple[str, ...]) -> int:
    return sum(lower_text.count(term) for term in terms)


def _normalize_reference(reference: str) -> str:
    return reference.strip().upper()
