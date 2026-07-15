"""Deterministic signal extraction for source document role classification."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ..contracts.l4_candidate_detection import (
    ConfidenceLabel,
    ConfidenceScore,
    EvidenceSpan,
    EvidenceType,
    SourceFileType,
)
from .models import DeterministicDocumentSignals

PAGE_MARKER_PATTERN = re.compile(r"^--- PAGE (?P<page>\d+) ---$", re.MULTILINE)
NUMBERED_STEP_PATTERN = re.compile(r"(?im)^\s*(?:\d+[.)]|step\s+\d+\b)")
BULLET_PATTERN = re.compile(r"(?m)^\s*(?:[-*•]|\u2022|[a-z]\))\s+")
SYSTEM_REFERENCE_PATTERN = re.compile(
    r"\b(?:[A-Z]{1,5}[.-]\d{1,4}|[A-Z]{2,5}\d{2,4}|Z[A-Z0-9]{3,})\b"
)

PROCEDURAL_VERBS = (
    "access",
    "click",
    "complete",
    "double click",
    "enter",
    "execute",
    "go into",
    "login",
    "log in",
    "navigate",
    "post",
    "review",
    "run",
    "save",
    "select",
    "validate",
)
JOB_AID_INDICATORS = (
    "app name",
    "business condition",
    "cfin roles",
    "job aid",
    "prerequisite",
    "process for executing",
    "purpose",
    "step",
    "table of contents",
    "validation report",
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
    "session activities",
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
    "responsible for",
    "responsibilities",
    "sections",
    "threshold",
)
ACTION_PHRASES = (
    "in order to",
    "the following steps",
    "when happy",
    "once changed",
    "to change",
    "to clear",
)
PROCEDURE_HEADINGS = (
    "automatic clearing",
    "manual clearing",
    "change document",
    "charge off",
    "write off",
    "process for executing",
)


def extract_deterministic_signals(
    document_text: str,
    payload: Mapping[str, Any] | None,
) -> DeterministicDocumentSignals:
    """Extract deterministic whole-document classification signals."""

    normalized_payload, malformed_payload = _normalize_payload(payload)
    source_file_name = _payload_str(normalized_payload, "source_file_name") or "unknown"
    document_id = _payload_str(normalized_payload, "document_id") or source_file_name
    source_file_type = _source_file_type(normalized_payload, source_file_name)
    page_marker_count = len(PAGE_MARKER_PATTERN.findall(document_text))
    payload_page_count = _payload_int(normalized_payload, "page_count")
    page_count = payload_page_count or _pages_len(normalized_payload) or page_marker_count or None
    images = normalized_payload.get("images")
    payload_image_count = len(images) if isinstance(images, list) else 0

    lower_text = document_text.lower()
    unique_system_references = sorted(set(SYSTEM_REFERENCE_PATTERN.findall(document_text)))

    return DeterministicDocumentSignals(
        document_id=document_id,
        source_file_name=source_file_name,
        source_file_type=source_file_type,
        page_count=page_count,
        page_marker_count=page_marker_count,
        text_length=len(document_text),
        line_count=len(document_text.splitlines()),
        image_block_count=lower_text.count("[image block]"),
        payload_image_count=payload_image_count,
        screenshot_image_count=_count_screenshot_images(document_text, normalized_payload),
        numbered_step_count=len(NUMBERED_STEP_PATTERN.findall(document_text)),
        bullet_count=len(BULLET_PATTERN.findall(document_text)),
        procedural_verb_count=_count_terms(lower_text, PROCEDURAL_VERBS),
        job_aid_indicator_count=_count_terms(lower_text, JOB_AID_INDICATORS),
        training_indicator_count=_count_terms(lower_text, TRAINING_INDICATORS),
        workshop_indicator_count=_count_terms(lower_text, WORKSHOP_INDICATORS),
        conceptual_indicator_count=_count_terms(lower_text, CONCEPTUAL_INDICATORS),
        action_phrase_count=_count_terms(lower_text, ACTION_PHRASES),
        unique_system_references=unique_system_references,
        system_reference_mention_count=len(SYSTEM_REFERENCE_PATTERN.findall(document_text)),
        repeated_procedure_heading_count=_count_terms(lower_text, PROCEDURE_HEADINGS),
        missing_page_markers=page_marker_count == 0,
        malformed_payload=malformed_payload,
        unsupported_file_type=source_file_type == SourceFileType.UNKNOWN,
    )


def build_classification_evidence(
    document_text: str,
    signals: DeterministicDocumentSignals,
) -> list[EvidenceSpan]:
    """Build compact evidence spans without copying large source content."""

    evidence_specs = [
        (
            "evidence-document-start",
            EvidenceType.TEXT_SPAN,
            lambda line: bool(line.strip()) and not PAGE_MARKER_PATTERN.match(line.strip()),
            "First non-empty source text.",
        ),
        (
            "evidence-job-aid-indicator",
            EvidenceType.HEADING,
            _contains_any(JOB_AID_INDICATORS),
            "Job aid or procedural-document indicator.",
        ),
        (
            "evidence-procedural-action",
            EvidenceType.TEXT_SPAN,
            _contains_any((*PROCEDURAL_VERBS, *ACTION_PHRASES)),
            "Executable action or procedural instruction.",
        ),
        (
            "evidence-numbered-step",
            EvidenceType.NUMBERED_STEP,
            lambda line: bool(NUMBERED_STEP_PATTERN.search(line)),
            "Numbered step.",
        ),
        (
            "evidence-system-reference",
            EvidenceType.TEXT_SPAN,
            lambda line: bool(SYSTEM_REFERENCE_PATTERN.search(line)),
            "System, app, report, or transaction reference.",
        ),
        (
            "evidence-training-indicator",
            EvidenceType.TEXT_SPAN,
            _contains_any(TRAINING_INDICATORS),
            "Training or reference-material indicator.",
        ),
        (
            "evidence-workshop-indicator",
            EvidenceType.TEXT_SPAN,
            _contains_any(WORKSHOP_INDICATORS),
            "Workshop or discussion indicator.",
        ),
        (
            "evidence-conceptual-indicator",
            EvidenceType.TEXT_SPAN,
            _contains_any(CONCEPTUAL_INDICATORS),
            "Conceptual or reference-material indicator.",
        ),
        (
            "evidence-screenshot-indicator",
            EvidenceType.IMAGE_DESCRIPTION,
            lambda line: "image type: screenshot" in line.lower(),
            "Screenshot indicator from extracted image metadata.",
        ),
    ]

    spans: list[EvidenceSpan] = []
    for evidence_id, evidence_type, predicate, rationale in evidence_specs:
        span = _find_evidence_span(document_text, evidence_id, evidence_type, predicate, rationale)
        if span is not None:
            spans.append(span)

    if signals.missing_page_markers or signals.malformed_payload or signals.text_length == 0:
        spans.append(
            EvidenceSpan(
                evidence_id="evidence-source-quality",
                evidence_type=EvidenceType.METADATA,
                source_unit_id="document",
                text_snippet="Source quality signal calculated from processed bundle metadata.",
                confidence=ConfidenceScore(
                    score=0.8,
                    label=ConfidenceLabel.HIGH,
                    rationale="Deterministic metadata quality check.",
                ),
            )
        )

    if not spans:
        spans.append(
            EvidenceSpan(
                evidence_id="evidence-empty-document",
                evidence_type=EvidenceType.METADATA,
                source_unit_id="document",
                text_snippet="No usable document text was supplied.",
                confidence=ConfidenceScore(
                    score=0.95,
                    label=ConfidenceLabel.HIGH,
                    rationale="Deterministic empty-text check.",
                ),
            )
        )

    return spans


def _normalize_payload(payload: Mapping[str, Any] | None) -> tuple[dict[str, Any], bool]:
    if payload is None:
        return {}, True
    if isinstance(payload, Mapping):
        return dict(payload), False
    return {}, True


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


def _pages_len(payload: Mapping[str, Any]) -> int | None:
    pages = payload.get("pages")
    if isinstance(pages, list) and pages:
        return len(pages)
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


def _count_screenshot_images(document_text: str, payload: Mapping[str, Any]) -> int:
    text_count = document_text.lower().count("image type: screenshot")
    images = payload.get("images")
    if not isinstance(images, list):
        return text_count
    payload_count = sum(
        1
        for image in images
        if isinstance(image, Mapping)
        and (
            "screenshot" in str(image.get("visual_description", "")).lower()
            or "screenshot" in str(image.get("ocr_text", "")).lower()
        )
    )
    return max(text_count, payload_count)


def _count_terms(lower_text: str, terms: tuple[str, ...]) -> int:
    return sum(lower_text.count(term.lower()) for term in terms)


def _contains_any(terms: tuple[str, ...]):
    normalized_terms = tuple(term.lower() for term in terms)

    def predicate(line: str) -> bool:
        lower_line = line.lower()
        return any(term in lower_line for term in normalized_terms)

    return predicate


def _find_evidence_span(
    document_text: str,
    evidence_id: str,
    evidence_type: EvidenceType,
    predicate,
    rationale: str,
) -> EvidenceSpan | None:
    current_page: int | None = None
    for line_number, line in enumerate(document_text.splitlines(), start=1):
        page_match = PAGE_MARKER_PATTERN.match(line.strip())
        if page_match:
            current_page = int(page_match.group("page"))
            continue
        if predicate(line):
            snippet = line.strip()[:280] or rationale
            return EvidenceSpan(
                evidence_id=evidence_id,
                evidence_type=evidence_type,
                page_number=current_page,
                source_unit_id=f"line-{line_number}",
                line_start=line_number,
                line_end=line_number,
                text_snippet=snippet,
                confidence=ConfidenceScore(
                    score=0.82,
                    label=ConfidenceLabel.HIGH,
                    rationale=rationale,
                ),
            )
    return None
