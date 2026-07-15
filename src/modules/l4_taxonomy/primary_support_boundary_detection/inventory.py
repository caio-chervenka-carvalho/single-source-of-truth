"""Deterministic source inventory for primary/support boundary detection."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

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
TRANSITION_PHRASES = (
    "once",
    "return",
    "if you",
    "however",
    "other ways",
    "to do this",
    "in these circumstances",
    "if clearing",
)
PROCESS_START_PHRASES = (
    "go into",
    "enter",
    "in order to",
    "the following steps",
    "to clear",
    "to change",
    "other ways to use",
)
PROCESS_END_PHRASES = (
    "save",
    "posted",
    "document will generate",
    "for further assistance",
    "return the document",
)


class InventoryModel(BaseModel):
    """Base model for deterministic inventory records."""

    model_config = ConfigDict(extra="forbid")


class SourcePageInventory(InventoryModel):
    """Structured inventory for one source page."""

    page_number: int = Field(ge=1)
    source_unit_id: str
    heading: str | None = None
    text: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    image_ids: list[str] = Field(default_factory=list)
    image_placeholders: list[str] = Field(default_factory=list)
    table_ids: list[str] = Field(default_factory=list)
    system_references: list[str] = Field(default_factory=list)
    numbered_step_count: int = Field(ge=0)
    bullet_count: int = Field(ge=0)
    procedural_verb_count: int = Field(ge=0)
    image_block_count: int = Field(ge=0)
    screenshot_count: int = Field(ge=0)
    table_count: int = Field(ge=0)
    transition_phrase_count: int = Field(ge=0)
    process_start_indicator_count: int = Field(ge=0)
    process_end_indicator_count: int = Field(ge=0)
    candidate_evidence_ids: list[str] = Field(default_factory=list)
    candidate_ids: list[str] = Field(default_factory=list)


class DocumentInventory(InventoryModel):
    """Structured source inventory used by this module."""

    document_id: str
    source_file_name: str
    page_count: int = Field(ge=1)
    input_fingerprint: str
    pages: list[SourcePageInventory]
    image_ids: list[str] = Field(default_factory=list)
    image_ids_by_page: dict[int, list[str]] = Field(default_factory=dict)
    image_placeholders_by_page: dict[int, list[str]] = Field(default_factory=dict)
    source_unit_ids: list[str] = Field(default_factory=list)
    system_reference_pages: dict[str, list[int]] = Field(default_factory=dict)
    missing_page_markers: bool
    malformed_payload: bool

    def page(self, page_number: int) -> SourcePageInventory | None:
        """Return the page inventory for a one-based page number."""

        for page in self.pages:
            if page.page_number == page_number:
                return page
        return None


def build_document_inventory(
    *,
    document_text: str,
    payload: Mapping[str, Any],
    page_count: int,
    document_id: str,
    source_file_name: str,
    candidate_artifact: Mapping[str, Any],
    classification_artifact: Mapping[str, Any],
) -> DocumentInventory:
    """Build deterministic page/source-unit inventory before AI reasoning."""

    pages = _extract_pages(document_text)
    normalized_pages = _pad_missing_pages(pages, page_count)
    image_ids_by_page, placeholders_by_page = _payload_images_by_page(payload)
    candidate_evidence_by_page, candidate_ids_by_page = _candidate_coverage(candidate_artifact)
    reference_pages: dict[str, set[int]] = defaultdict(set)

    enriched_pages: list[SourcePageInventory] = []
    for page in normalized_pages:
        image_ids = image_ids_by_page.get(page.page_number, [])
        placeholders = placeholders_by_page.get(page.page_number, [])
        refs = sorted(set(page.system_references))
        for reference in refs:
            reference_pages[reference].add(page.page_number)
        enriched_pages.append(
            page.model_copy(
                update={
                    "image_ids": image_ids,
                    "image_placeholders": placeholders,
                    "candidate_evidence_ids": candidate_evidence_by_page.get(
                        page.page_number, []
                    ),
                    "candidate_ids": candidate_ids_by_page.get(page.page_number, []),
                }
            )
        )

    fingerprint_payload = {
        "classification": classification_artifact,
        "candidate": candidate_artifact,
        "document_text_sha256": hashlib.sha256(document_text.encode("utf-8")).hexdigest(),
        "payload": payload,
    }
    input_fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    return DocumentInventory(
        document_id=document_id,
        source_file_name=source_file_name,
        page_count=page_count,
        input_fingerprint=input_fingerprint,
        pages=enriched_pages,
        image_ids=sorted(
            {image_id for values in image_ids_by_page.values() for image_id in values}
        ),
        image_ids_by_page={page: values for page, values in sorted(image_ids_by_page.items())},
        image_placeholders_by_page={
            page: values for page, values in sorted(placeholders_by_page.items())
        },
        source_unit_ids=[page.source_unit_id for page in enriched_pages],
        system_reference_pages={
            reference: sorted(pages) for reference, pages in sorted(reference_pages.items())
        },
        missing_page_markers=len(PAGE_MARKER_PATTERN.findall(document_text)) == 0,
        malformed_payload=not isinstance(payload, Mapping),
    )


def _extract_pages(document_text: str) -> list[SourcePageInventory]:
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
        _build_page_inventory(page_number, line_start, page_lines)
        for page_number, line_start, page_lines in pages
    ]


def _build_page_inventory(
    page_number: int,
    line_start: int,
    page_lines: list[str],
) -> SourcePageInventory:
    text = "\n".join(page_lines)
    lower_text = text.lower()
    return SourcePageInventory(
        page_number=page_number,
        source_unit_id=f"page-{page_number}",
        heading=_page_heading(page_lines),
        text=text,
        line_start=line_start,
        line_end=max(line_start, line_start + len(page_lines) - 1),
        system_references=sorted(
            {_normalize_reference(match) for match in SYSTEM_REFERENCE_PATTERN.findall(text)}
        ),
        numbered_step_count=len(NUMBERED_STEP_PATTERN.findall(text)),
        bullet_count=len(BULLET_PATTERN.findall(text)),
        procedural_verb_count=_count_terms(lower_text, PROCEDURAL_VERBS),
        image_block_count=lower_text.count("[image block]"),
        screenshot_count=lower_text.count("image type: screenshot"),
        table_count=lower_text.count("image type: table"),
        transition_phrase_count=_count_terms(lower_text, TRANSITION_PHRASES),
        process_start_indicator_count=_count_terms(lower_text, PROCESS_START_PHRASES),
        process_end_indicator_count=_count_terms(lower_text, PROCESS_END_PHRASES),
    )


def _pad_missing_pages(
    pages: list[SourcePageInventory],
    page_count: int,
) -> list[SourcePageInventory]:
    by_number = {page.page_number: page for page in pages}
    normalized: list[SourcePageInventory] = []
    for page_number in range(1, page_count + 1):
        page = by_number.get(page_number)
        if page is not None:
            normalized.append(page)
            continue
        normalized.append(
            SourcePageInventory(
                page_number=page_number,
                source_unit_id=f"page-{page_number}",
                heading=None,
                text="",
                line_start=1,
                line_end=1,
                numbered_step_count=0,
                bullet_count=0,
                procedural_verb_count=0,
                image_block_count=0,
                screenshot_count=0,
                table_count=0,
                transition_phrase_count=0,
                process_start_indicator_count=0,
                process_end_indicator_count=0,
            )
        )
    return normalized


def _payload_images_by_page(
    payload: Mapping[str, Any],
) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
    image_ids_by_page: dict[int, list[str]] = defaultdict(list)
    placeholders_by_page: dict[int, list[str]] = defaultdict(list)
    images = payload.get("images")
    if not isinstance(images, Sequence) or isinstance(images, (str, bytes)):
        return {}, {}

    for image in images:
        if not isinstance(image, Mapping):
            continue
        page_number = image.get("page_number")
        image_id = image.get("image_id")
        placeholder = image.get("placeholder")
        if isinstance(page_number, int) and page_number > 0 and isinstance(image_id, str):
            image_ids_by_page[page_number].append(image_id)
        if isinstance(page_number, int) and page_number > 0 and isinstance(placeholder, str):
            placeholders_by_page[page_number].append(placeholder)

    return dict(image_ids_by_page), dict(placeholders_by_page)


def _candidate_coverage(
    candidate_artifact: Mapping[str, Any],
) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
    evidence_by_page: dict[int, set[str]] = defaultdict(set)
    candidate_ids_by_page: dict[int, set[str]] = defaultdict(set)
    for candidate in _all_candidate_dicts(candidate_artifact):
        candidate_id = candidate.get("candidate_id")
        if not isinstance(candidate_id, str):
            continue
        for page in candidate.get("source_pages", []):
            if isinstance(page, int):
                candidate_ids_by_page[page].add(candidate_id)
        for hint in candidate.get("downstream_boundary_hints", []):
            if not isinstance(hint, Mapping):
                continue
            for page in hint.get("included_pages", []):
                if isinstance(page, int):
                    candidate_ids_by_page[page].add(candidate_id)
        for evidence in candidate.get("evidence_spans", []):
            if not isinstance(evidence, Mapping):
                continue
            page = evidence.get("page_number")
            evidence_id = evidence.get("evidence_id")
            if isinstance(page, int) and isinstance(evidence_id, str):
                evidence_by_page[page].add(evidence_id)
                candidate_ids_by_page[page].add(candidate_id)
    return (
        {page: sorted(ids) for page, ids in evidence_by_page.items()},
        {page: sorted(ids) for page, ids in candidate_ids_by_page.items()},
    )


def _all_candidate_dicts(candidate_artifact: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    candidates: list[Mapping[str, Any]] = []
    for bucket in ("detected_candidates", "rejected_candidates", "non_l4_mentions"):
        records = candidate_artifact.get(bucket)
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            continue
        candidates.extend(record for record in records if isinstance(record, Mapping))
    return candidates


def _page_heading(lines: list[str]) -> str | None:
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        lowered = stripped.lower()
        if lowered.startswith("[image") or lowered.startswith("image type"):
            continue
        if lowered.startswith("image description") or lowered.startswith("image hints"):
            continue
        if stripped.startswith("{{"):
            continue
        return stripped[:160]
    return None


def _count_terms(lower_text: str, terms: tuple[str, ...]) -> int:
    return sum(lower_text.count(term) for term in terms)


def _normalize_reference(reference: str) -> str:
    return reference.strip().upper()
