"""Deterministic content inventory for support-context and L4 planning."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..contracts.l4_candidate_detection import SystemReference
from ..contracts.primary_support_boundary_detection import (
    BoundaryRangeType,
    CandidateBoundaryResolution,
    CandidateResolutionStatus,
    PageOwnershipType,
    PrimarySupportBoundaryResult,
)

PAGE_MARKER_PATTERN = re.compile(r"^--- PAGE (?P<page>\d+) ---\s*$", re.MULTILINE)
SYSTEM_REFERENCE_PATTERN = re.compile(
    r"\b(?:[A-Z]{1,5}[.-]\d{1,4}|[A-Z]{1,6}\d{1,4}|Z[A-Z0-9]{3,})\b"
)
NUMBERED_STEP_PATTERN = re.compile(r"(?im)^\s*(?:\d+[.)]|step\s+\d+\b)")
FIELD_LIKE_PATTERN = re.compile(
    r"(?i)\b(company code|account|clearing date|posting date|currency|period|profit center|"
    r"assignment|reference|document number|trading partner|functional area|cost center)\b"
)

PROCEDURAL_TERMS = (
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
    "press",
    "review",
    "run",
    "save",
    "select",
    "tick",
    "validate",
)

NOISE_TERMS = (
    "copyright",
    "all rights reserved",
    "page ",
    "version history",
    "table of contents",
)


class InventoryModel(BaseModel):
    """Base model for deterministic inventory records."""

    model_config = ConfigDict(extra="forbid")


class PlanningSourcePage(InventoryModel):
    """One source page with text and extraction references."""

    page_number: int = Field(ge=1)
    source_unit_id: str
    heading: str | None = None
    text: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    image_ids: list[str] = Field(default_factory=list)
    image_placeholders: list[str] = Field(default_factory=list)
    table_ids: list[str] = Field(default_factory=list)
    ownership_type: PageOwnershipType | None = Field(default=None)
    candidate_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    system_references: list[str] = Field(default_factory=list)


class PlanningContentBlock(InventoryModel):
    """Finer-grained source block used for classification and planning."""

    block_id: str
    page_number: int = Field(ge=1)
    source_unit_id: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    text: str
    block_type: str
    heading: str | None = None
    image_ids: list[str] = Field(default_factory=list)
    image_placeholders: list[str] = Field(default_factory=list)
    table_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    boundary_range_ids: list[str] = Field(default_factory=list)
    owner_candidate_ids: list[str] = Field(default_factory=list)
    ownership_type: PageOwnershipType | None = Field(default=None)
    boundary_range_types: list[BoundaryRangeType] = Field(default_factory=list)
    system_references: list[str] = Field(default_factory=list)
    procedural_term_count: int = Field(ge=0)
    field_term_count: int = Field(ge=0)
    is_noise_like: bool

    @property
    def text_preview(self) -> str:
        """Return a compact preview for prompts and summaries."""

        return _compact(self.text, limit=260)


class CandidatePlanningInventory(InventoryModel):
    """Source inventory scoped to one upstream candidate resolution."""

    candidate_id: str
    candidate_title: str
    candidate_status: CandidateResolutionStatus
    should_generate_l4: bool
    plan_eligible: bool
    primary_process: str | None = None
    primary_t_code_or_app: SystemReference | None = None
    core_pages: list[int] = Field(default_factory=list)
    support_pages: list[int] = Field(default_factory=list)
    shared_pages: list[int] = Field(default_factory=list)
    transition_pages: list[int] = Field(default_factory=list)
    unresolved_pages: list[int] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    review_flag_codes: list[str] = Field(default_factory=list)
    resolution_notes: list[str] = Field(default_factory=list)
    blocks: list[PlanningContentBlock] = Field(default_factory=list)

    @property
    def all_pages(self) -> list[int]:
        """Return all source pages attached to this candidate."""

        return sorted(
            set(
                self.core_pages
                + self.support_pages
                + self.shared_pages
                + self.transition_pages
                + self.unresolved_pages
            )
        )


class PlanningDocumentInventory(InventoryModel):
    """Structured deterministic inventory for this module."""

    document_id: str
    source_file_name: str
    page_count: int = Field(ge=1)
    input_fingerprint: str
    pages: list[PlanningSourcePage]
    blocks: list[PlanningContentBlock]
    candidates: list[CandidatePlanningInventory]
    image_ids: list[str] = Field(default_factory=list)
    image_ids_by_page: dict[int, list[str]] = Field(default_factory=dict)
    image_placeholders_by_page: dict[int, list[str]] = Field(default_factory=dict)
    table_ids: list[str] = Field(default_factory=list)
    table_ids_by_page: dict[int, list[str]] = Field(default_factory=dict)
    source_unit_ids: list[str] = Field(default_factory=list)
    missing_page_markers: bool
    malformed_payload: bool

    def candidate(self, candidate_id: str) -> CandidatePlanningInventory | None:
        """Return the inventory for a candidate."""

        for candidate in self.candidates:
            if candidate.candidate_id == candidate_id:
                return candidate
        return None


def build_planning_document_inventory(
    *,
    boundaries: PrimarySupportBoundaryResult,
    boundary_artifact: Mapping[str, Any],
    document_text: str,
    payload: Mapping[str, Any],
) -> PlanningDocumentInventory:
    """Build deterministic source inventory before AI reasoning."""

    raw_pages = _extract_pages(document_text)
    image_ids_by_page, placeholders_by_page = _payload_images_by_page(payload)
    table_ids_by_page = _boundary_tables_by_page(boundaries)
    page_assignment_by_number = {
        assignment.page_number: assignment for assignment in boundaries.page_assignments
    }
    pages = _normalize_pages(
        raw_pages=raw_pages,
        page_count=boundaries.metadata.page_count,
        image_ids_by_page=image_ids_by_page,
        placeholders_by_page=placeholders_by_page,
        table_ids_by_page=table_ids_by_page,
        page_assignment_by_number=page_assignment_by_number,
    )
    blocks = _build_blocks(
        pages=pages,
        image_ids_by_page=image_ids_by_page,
        placeholders_by_page=placeholders_by_page,
        table_ids_by_page=table_ids_by_page,
        boundaries=boundaries,
    )
    candidates = [
        _candidate_inventory(candidate, blocks)
        for candidate in boundaries.candidate_resolutions
    ]

    fingerprint_payload = {
        "boundary": boundary_artifact,
        "document_text_sha256": hashlib.sha256(document_text.encode("utf-8")).hexdigest(),
        "payload": payload,
    }
    input_fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    return PlanningDocumentInventory(
        document_id=boundaries.document_id,
        source_file_name=boundaries.source_file_name,
        page_count=boundaries.metadata.page_count,
        input_fingerprint=input_fingerprint,
        pages=pages,
        blocks=blocks,
        candidates=candidates,
        image_ids=sorted(
            {image_id for values in image_ids_by_page.values() for image_id in values}
        ),
        image_ids_by_page={page: values for page, values in sorted(image_ids_by_page.items())},
        image_placeholders_by_page={
            page: values for page, values in sorted(placeholders_by_page.items())
        },
        table_ids=sorted(
            {table_id for values in table_ids_by_page.values() for table_id in values}
        ),
        table_ids_by_page={page: values for page, values in sorted(table_ids_by_page.items())},
        source_unit_ids=[page.source_unit_id for page in pages],
        missing_page_markers=len(PAGE_MARKER_PATTERN.findall(document_text)) == 0,
        malformed_payload=not isinstance(payload, Mapping),
    )


def _extract_pages(document_text: str) -> list[tuple[int, int, list[str]]]:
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
    return pages


def _normalize_pages(
    *,
    raw_pages: list[tuple[int, int, list[str]]],
    page_count: int,
    image_ids_by_page: dict[int, list[str]],
    placeholders_by_page: dict[int, list[str]],
    table_ids_by_page: dict[int, list[str]],
    page_assignment_by_number,
) -> list[PlanningSourcePage]:
    by_number = {
        page_number: (line_start, page_lines)
        for page_number, line_start, page_lines in raw_pages
    }
    pages: list[PlanningSourcePage] = []
    for page_number in range(1, page_count + 1):
        line_start, page_lines = by_number.get(page_number, (1, []))
        text = "\n".join(page_lines)
        assignment = page_assignment_by_number.get(page_number)
        pages.append(
            PlanningSourcePage(
                page_number=page_number,
                source_unit_id=f"page-{page_number}",
                heading=_page_heading(page_lines),
                text=text,
                line_start=line_start,
                line_end=max(line_start, line_start + len(page_lines) - 1),
                image_ids=image_ids_by_page.get(page_number, []),
                image_placeholders=placeholders_by_page.get(page_number, []),
                table_ids=table_ids_by_page.get(page_number, []),
                ownership_type=assignment.ownership_type if assignment is not None else None,
                candidate_ids=assignment.candidate_ids if assignment is not None else [],
                evidence_ids=assignment.evidence_ids if assignment is not None else [],
                system_references=sorted(
                    {
                        _normalize_reference(match)
                        for match in SYSTEM_REFERENCE_PATTERN.findall(text)
                    }
                ),
            )
        )
    return pages


def _build_blocks(
    *,
    pages: list[PlanningSourcePage],
    image_ids_by_page: dict[int, list[str]],
    placeholders_by_page: dict[int, list[str]],
    table_ids_by_page: dict[int, list[str]],
    boundaries: PrimarySupportBoundaryResult,
) -> list[PlanningContentBlock]:
    evidence_by_page, ranges_by_page, range_types_by_page = _boundary_evidence_and_ranges_by_page(
        boundaries
    )
    blocks: list[PlanningContentBlock] = []
    for page in pages:
        raw_blocks = _split_page_blocks(page)
        image_index = 0
        table_index = 0
        page_image_ids = image_ids_by_page.get(page.page_number, [])
        page_placeholders = placeholders_by_page.get(page.page_number, [])
        page_table_ids = table_ids_by_page.get(page.page_number, [])
        for block_index, (line_start, line_end, text) in enumerate(raw_blocks, start=1):
            lower_text = text.lower()
            block_image_ids: list[str] = []
            block_placeholders: list[str] = []
            if "[image block]" in lower_text or "image type:" in lower_text:
                if image_index < len(page_image_ids):
                    block_image_ids = [page_image_ids[image_index]]
                if image_index < len(page_placeholders):
                    block_placeholders = [page_placeholders[image_index]]
                image_index += 1

            block_table_ids: list[str] = []
            if "image type: table" in lower_text or " table" in lower_text:
                if table_index < len(page_table_ids):
                    block_table_ids = [page_table_ids[table_index]]
                    table_index += 1
            elif page_table_ids and block_index == 1:
                block_table_ids = page_table_ids[:1]

            procedural_count = _count_terms(lower_text, PROCEDURAL_TERMS)
            block_type = _block_type(text, block_image_ids, block_table_ids)
            blocks.append(
                PlanningContentBlock(
                    block_id=f"page-{page.page_number}-block-{block_index}",
                    page_number=page.page_number,
                    source_unit_id=page.source_unit_id,
                    line_start=line_start,
                    line_end=line_end,
                    text=text,
                    block_type=block_type,
                    heading=page.heading,
                    image_ids=block_image_ids,
                    image_placeholders=block_placeholders,
                    table_ids=block_table_ids,
                    evidence_ids=evidence_by_page.get(page.page_number, []),
                    boundary_range_ids=ranges_by_page.get(page.page_number, []),
                    owner_candidate_ids=page.candidate_ids,
                    ownership_type=page.ownership_type,
                    boundary_range_types=range_types_by_page.get(page.page_number, []),
                    system_references=page.system_references,
                    procedural_term_count=procedural_count,
                    field_term_count=len(FIELD_LIKE_PATTERN.findall(text)),
                    is_noise_like=_is_noise_like(text, block_type),
                )
            )
    return blocks


def _split_page_blocks(page: PlanningSourcePage) -> list[tuple[int, int, str]]:
    lines = page.text.splitlines()
    blocks: list[tuple[int, int, list[str]]] = []
    current_start = page.line_start
    current_lines: list[str] = []
    for offset, line in enumerate(lines):
        source_line = page.line_start + offset
        if not line.strip():
            if current_lines:
                blocks.append((current_start, source_line - 1, current_lines))
                current_lines = []
            current_start = source_line + 1
            continue
        if not current_lines:
            current_start = source_line
        current_lines.append(line)
    if current_lines:
        blocks.append((current_start, page.line_start + len(lines) - 1, current_lines))

    normalized = [
        (line_start, line_end, "\n".join(block_lines).strip())
        for line_start, line_end, block_lines in blocks
        if "\n".join(block_lines).strip()
    ]
    if normalized:
        return normalized
    return [(page.line_start, page.line_end, page.text.strip())] if page.text.strip() else []


def _candidate_inventory(
    candidate: CandidateBoundaryResolution,
    blocks: list[PlanningContentBlock],
) -> CandidatePlanningInventory:
    pages = sorted(
        set(
            candidate.core_pages
            + candidate.support_pages
            + candidate.shared_pages
            + candidate.transition_pages
            + candidate.unresolved_pages
        )
    )
    candidate_blocks = [block for block in blocks if block.page_number in pages]
    return CandidatePlanningInventory(
        candidate_id=candidate.candidate_id,
        candidate_title=candidate.candidate_title,
        candidate_status=candidate.candidate_status,
        should_generate_l4=candidate.should_generate_l4,
        plan_eligible=candidate.candidate_status
        in {
            CandidateResolutionStatus.CONFIRMED,
            CandidateResolutionStatus.REQUIRES_REVIEW,
        },
        primary_process=candidate.primary_process,
        primary_t_code_or_app=candidate.primary_t_code_or_app,
        core_pages=candidate.core_pages,
        support_pages=candidate.support_pages,
        shared_pages=candidate.shared_pages,
        transition_pages=candidate.transition_pages,
        unresolved_pages=candidate.unresolved_pages,
        evidence_ids=candidate.evidence_ids,
        review_flag_codes=[flag.code.value for flag in candidate.review_flags],
        resolution_notes=candidate.resolution_notes,
        blocks=candidate_blocks,
    )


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


def _boundary_tables_by_page(
    boundaries: PrimarySupportBoundaryResult,
) -> dict[int, list[str]]:
    table_ids_by_page: dict[int, set[str]] = defaultdict(set)
    for candidate in boundaries.candidate_resolutions:
        for boundary in candidate.final_boundaries:
            for page in boundary.included_pages:
                table_ids_by_page[page].update(boundary.table_ids)
    for assignment in boundaries.page_assignments:
        table_ids_by_page[assignment.page_number].update(assignment.table_ids)
    return {page: sorted(table_ids) for page, table_ids in table_ids_by_page.items()}


def _boundary_evidence_and_ranges_by_page(
    boundaries: PrimarySupportBoundaryResult,
) -> tuple[dict[int, list[str]], dict[int, list[str]], dict[int, list[BoundaryRangeType]]]:
    evidence_by_page: dict[int, set[str]] = defaultdict(set)
    ranges_by_page: dict[int, set[str]] = defaultdict(set)
    range_types_by_page: dict[int, set[BoundaryRangeType]] = defaultdict(set)
    for assignment in boundaries.page_assignments:
        evidence_by_page[assignment.page_number].update(assignment.evidence_ids)
    for candidate in boundaries.candidate_resolutions:
        for boundary in candidate.final_boundaries:
            for page in boundary.included_pages:
                ranges_by_page[page].add(boundary.range_id)
                range_types_by_page[page].add(boundary.range_type)
                evidence_by_page[page].update(boundary.text_span_ids)
    return (
        {page: sorted(values) for page, values in evidence_by_page.items()},
        {page: sorted(values) for page, values in ranges_by_page.items()},
        {
            page: sorted(values, key=lambda item: item.value)
            for page, values in range_types_by_page.items()
        },
    )


def _block_type(text: str, image_ids: list[str], table_ids: list[str]) -> str:
    lower_text = text.lower()
    if table_ids or "image type: table" in lower_text:
        return "table"
    if image_ids or "[image block]" in lower_text or "image type:" in lower_text:
        return "image"
    if NUMBERED_STEP_PATTERN.search(text):
        return "numbered_step"
    if FIELD_LIKE_PATTERN.search(text):
        return "field_or_input"
    if _count_terms(lower_text, PROCEDURAL_TERMS):
        return "procedural_text"
    return "text"


def _is_noise_like(text: str, block_type: str) -> bool:
    lower_text = text.lower().strip()
    if not lower_text:
        return True
    if block_type == "image" and "image type: logo" in lower_text:
        return True
    if any(term in lower_text for term in NOISE_TERMS):
        if "process" not in lower_text and "report" not in lower_text:
            return True
    if lower_text.startswith("www.") or lower_text == "cargill":
        return True
    return False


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


def _compact(value: str, *, limit: int) -> str:
    compacted = " ".join(value.split())
    if len(compacted) <= limit:
        return compacted
    return compacted[: limit - 3].rstrip() + "..."
