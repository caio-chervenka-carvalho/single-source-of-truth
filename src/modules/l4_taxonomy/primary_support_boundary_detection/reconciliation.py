"""Deterministic reconciliation for primary/support boundary detection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from ..contracts.l4_candidate_detection import (
    CandidateType,
    ConfidenceLabel,
    ConfidenceScore,
    EvidenceSpan,
    IssueSeverity,
    L4CandidateDetectionCandidate,
    OutputStatus,
    ReviewFlag,
    ReviewFlagCode,
    SystemReference,
    SystemReferenceType,
)
from ..contracts.primary_support_boundary_detection import (
    BoundaryDiagnostics,
    BoundaryRangeType,
    BoundaryTraceabilitySummary,
    CandidateBoundaryResolution,
    CandidateResolutionStatus,
    PageAssignment,
    PageOwnershipType,
    PrimarySupportBoundaryMetadata,
    PrimarySupportBoundaryResult,
    ProcessRelationship,
    ProcessRelationshipRole,
    ResultResolutionStatus,
    SourceBoundaryRange,
    UpstreamArtifactReference,
)
from .inventory import DocumentInventory, SourcePageInventory
from .validators import ParsedBoundaryInputs


def build_reconciled_result(
    *,
    inputs: ParsedBoundaryInputs,
    inventory: DocumentInventory,
    payload: Mapping[str, Any],
    used_ai: bool,
    fallback_used: bool,
    retry_count: int,
    ai_attempted: bool,
    fallback_reason: str | None = None,
    notes: list[str] | None = None,
) -> PrimarySupportBoundaryResult:
    """Build a deterministic, globally reconciled boundary result."""

    candidates = inputs.candidates
    detected = list(candidates.detected_candidates)
    rejected = list(candidates.rejected_candidates)
    non_l4 = list(candidates.non_l4_mentions)
    all_candidates = [*detected, *rejected, *non_l4]
    confirmed_candidates = [
        candidate
        for candidate in detected
        if candidate.should_generate_l4
        and candidate.candidate_type == CandidateType.PRIMARY_L4_CANDIDATE
    ]
    candidate_pages = {
        candidate.candidate_id: _candidate_pages(candidate)
        for candidate in all_candidates
    }
    confirmed_page_counts = _page_candidate_counts(confirmed_candidates)
    confirmed_page_primary_names = _page_primary_names(confirmed_candidates)
    relationships = _build_process_relationships(
        all_candidates=all_candidates,
        global_supporting=candidates.global_supporting_processes,
        confirmed_candidates=confirmed_candidates,
        candidate_pages=candidate_pages,
    )
    relationship_ids_by_candidate = _relationship_ids_by_candidate(relationships)
    candidate_resolutions = [
        _build_candidate_resolution(
            candidate=candidate,
            inventory=inventory,
            candidate_pages=candidate_pages[candidate.candidate_id],
            confirmed_page_counts=confirmed_page_counts,
            confirmed_page_primary_names=confirmed_page_primary_names,
            relationship_ids=relationship_ids_by_candidate.get(candidate.candidate_id, []),
        )
        for candidate in all_candidates
    ]
    page_assignments = _build_page_assignments(
        inventory=inventory,
        confirmed_candidates=confirmed_candidates,
        all_candidates=all_candidates,
        candidate_pages=candidate_pages,
    )
    global_flags = _global_review_flags(candidates.review_flags, candidate_resolutions)
    resolution_status = _result_resolution_status(candidate_resolutions)
    traceability_summary = _traceability_summary(
        candidate_resolutions=candidate_resolutions,
        relationships=relationships,
        page_assignments=page_assignments,
        unassigned_pages=[],
    )
    metadata = PrimarySupportBoundaryMetadata(
        source_file_type=candidates.metadata.source_file_type,
        page_count=inventory.page_count,
        processed_text_path=_payload_str(payload, "processed_text_path"),
        processed_images_dir=_payload_str(payload, "processed_images_dir"),
        source_document_id=_payload_str(payload, "document_id"),
        source_schema_version=_payload_str(payload, "source_schema_version"),
        used_ai=used_ai,
        fallback_used=fallback_used,
        ai_model_name=None,
        retry_count=retry_count,
        notes=notes or [],
    )
    diagnostics = BoundaryDiagnostics(
        ai_attempted=ai_attempted,
        validation_error_count=1 if fallback_reason else 0,
        repair_attempt_count=retry_count,
        fallback_reason=fallback_reason,
        analyzed_page_count=inventory.page_count,
        input_validation_notes=[],
        reconciliation_notes=_reconciliation_notes(page_assignments, candidate_resolutions),
    )
    return PrimarySupportBoundaryResult(
        status=OutputStatus.IMPLEMENTATION_OUTPUT,
        resolution_status=resolution_status,
        document_id=candidates.document_id,
        source_file_name=candidates.source_file_name,
        document_role=candidates.document_role,
        upstream_artifacts=UpstreamArtifactReference(
            classification_schema_version=inputs.classification.schema_version,
            candidate_schema_version=candidates.schema_version,
            diagnostics_module_version=inputs.diagnostics.get("module_version"),
            classification_artifact_path=inputs.diagnostics.get("classification_artifact_path"),
            candidate_artifact_path=inputs.diagnostics.get("result_artifact_path"),
            diagnostics_artifact_path=None,
            input_fingerprint=inputs.diagnostics_input_fingerprint
            or inputs.candidate_input_fingerprint,
        ),
        candidate_resolutions=candidate_resolutions,
        process_relationships=relationships,
        page_assignments=page_assignments,
        unassigned_pages=[],
        global_review_flags=global_flags,
        confidence_summary=_result_confidence(resolution_status),
        traceability_summary=traceability_summary,
        metadata=metadata,
        diagnostics=diagnostics,
    )


def normalize_ai_result(
    *,
    proposed: PrimarySupportBoundaryResult,
    inputs: ParsedBoundaryInputs,
    inventory: DocumentInventory,
    payload: Mapping[str, Any],
    retry_count: int,
    notes: list[str],
) -> PrimarySupportBoundaryResult:
    """Normalize accepted AI result metadata while preserving AI decisions."""

    return proposed.model_copy(
        update={
            "status": OutputStatus.IMPLEMENTATION_OUTPUT,
            "document_id": inputs.candidates.document_id,
            "source_file_name": inputs.candidates.source_file_name,
            "document_role": inputs.candidates.document_role,
            "upstream_artifacts": UpstreamArtifactReference(
                classification_schema_version=inputs.classification.schema_version,
                candidate_schema_version=inputs.candidates.schema_version,
                diagnostics_module_version=inputs.diagnostics.get("module_version"),
                classification_artifact_path=inputs.diagnostics.get(
                    "classification_artifact_path"
                ),
                candidate_artifact_path=inputs.diagnostics.get("result_artifact_path"),
                diagnostics_artifact_path=None,
                input_fingerprint=inputs.diagnostics_input_fingerprint
                or inputs.candidate_input_fingerprint,
            ),
            "metadata": PrimarySupportBoundaryMetadata(
                source_file_type=inputs.candidates.metadata.source_file_type,
                page_count=inventory.page_count,
                processed_text_path=_payload_str(payload, "processed_text_path"),
                processed_images_dir=_payload_str(payload, "processed_images_dir"),
                source_document_id=_payload_str(payload, "document_id"),
                source_schema_version=_payload_str(payload, "source_schema_version"),
                used_ai=True,
                fallback_used=False,
                ai_model_name=proposed.metadata.ai_model_name,
                retry_count=retry_count,
                notes=notes,
            ),
            "diagnostics": proposed.diagnostics.model_copy(
                update={
                    "ai_attempted": True,
                    "repair_attempt_count": retry_count,
                    "analyzed_page_count": inventory.page_count,
                }
            ),
        }
    )


def _build_process_relationships(
    *,
    all_candidates: list[L4CandidateDetectionCandidate],
    global_supporting: list[SystemReference],
    confirmed_candidates: list[L4CandidateDetectionCandidate],
    candidate_pages: dict[str, list[int]],
) -> list[ProcessRelationship]:
    relationships: list[ProcessRelationship] = []
    for candidate in all_candidates:
        evidence_ids = _evidence_ids(candidate)
        pages = candidate_pages[candidate.candidate_id]
        if candidate.primary_t_code_or_app is not None:
            relationships.append(
                _relationship(
                    relationship_id=f"rel-{candidate.candidate_id}-primary",
                    reference=candidate.primary_t_code_or_app,
                    role=ProcessRelationshipRole.PRIMARY_PROCESS
                    if candidate.should_generate_l4
                    else ProcessRelationshipRole.SHARED_CONTEXT,
                    candidate_ids=[candidate.candidate_id],
                    evidence_ids=evidence_ids,
                    pages=pages,
                    rationale=(
                        f"{candidate.primary_t_code_or_app.name} is the primary reference for "
                        f"{candidate.candidate_title}."
                    ),
                    score=0.88 if candidate.should_generate_l4 else 0.62,
                )
            )

        for reference in candidate.supporting_t_codes_or_apps:
            relationships.append(
                _relationship(
                    relationship_id=(
                        f"rel-{candidate.candidate_id}-support-"
                        f"{_slug(reference.name)}"
                    ),
                    reference=reference,
                    role=_supporting_role(reference),
                    candidate_ids=[candidate.candidate_id],
                    evidence_ids=evidence_ids,
                    pages=pages,
                    rationale=f"{reference.name} supports but does not define this L4 scope.",
                    score=0.78,
                )
            )

        if candidate.candidate_type in {
            CandidateType.REJECTED_CANDIDATE,
            CandidateType.NON_L4_MENTION,
        }:
            relationships.append(
                ProcessRelationship(
                    relationship_id=f"rel-{candidate.candidate_id}-rejected",
                    reference_name=candidate.candidate_title,
                    t_code_or_app=None,
                    reference_type=SystemReferenceType.OTHER,
                    role=ProcessRelationshipRole.REJECTED_REFERENCE,
                    related_candidate_ids=[candidate.candidate_id],
                    evidence_ids=evidence_ids,
                    source_pages=pages,
                    rationale=candidate.evidence_summary,
                    confidence=_confidence(0.76, ConfidenceLabel.HIGH, "Rejected upstream."),
                    review_flags=candidate.review_flags,
                )
            )

    confirmed_by_page = _candidate_ids_by_page(confirmed_candidates)
    for reference in global_supporting:
        related_ids = sorted(
            {
                candidate_id
                for page in _reference_pages(reference, all_candidates)
                for candidate_id in confirmed_by_page.get(page, [])
            }
        )
        relationships.append(
            _relationship(
                relationship_id=f"rel-global-support-{_slug(reference.name)}",
                reference=reference,
                role=_supporting_role(reference),
                candidate_ids=related_ids,
                evidence_ids=[],
                pages=_reference_pages(reference, all_candidates),
                rationale=(
                    f"{reference.name} is supporting context and is not promoted to a "
                    "standalone primary L4."
                ),
                score=0.8,
            )
        )
    return relationships


def _build_candidate_resolution(
    *,
    candidate: L4CandidateDetectionCandidate,
    inventory: DocumentInventory,
    candidate_pages: list[int],
    confirmed_page_counts: dict[int, int],
    confirmed_page_primary_names: dict[int, set[str]],
    relationship_ids: list[str],
) -> CandidateBoundaryResolution:
    evidence_ids = _evidence_ids(candidate)
    overlap_pages = [page for page in candidate_pages if confirmed_page_counts.get(page, 0) > 1]
    shared_pages = _shared_overlap_pages(candidate, overlap_pages, confirmed_page_primary_names)
    transition_pages = [page for page in overlap_pages if page not in shared_pages]

    if (
        candidate.should_generate_l4
        and candidate.candidate_type == CandidateType.PRIMARY_L4_CANDIDATE
    ):
        core_pages = [
            page for page in candidate_pages if page not in set(shared_pages + transition_pages)
        ]
        final_boundaries = [
            *_ranges_for_pages(
                candidate_id=candidate.candidate_id,
                pages=core_pages,
                range_type=BoundaryRangeType.CORE,
                inventory=inventory,
                evidence=candidate.evidence_spans,
                rationale=f"Core procedural pages for {candidate.candidate_title}.",
            )
        ]
        if transition_pages:
            final_boundaries.extend(
                _ranges_for_pages(
                    candidate_id=candidate.candidate_id,
                    pages=transition_pages,
                    range_type=BoundaryRangeType.TRANSITION,
                    inventory=inventory,
                    evidence=candidate.evidence_spans,
                    rationale=(
                        "Transition pages are explicitly shared with adjacent process scopes."
                    ),
                )
            )
        if shared_pages:
            final_boundaries.extend(
                _ranges_for_pages(
                    candidate_id=candidate.candidate_id,
                    pages=shared_pages,
                    range_type=BoundaryRangeType.SHARED,
                    inventory=inventory,
                    evidence=candidate.evidence_spans,
                    rationale="Shared pages are part of nested or reusable process context.",
                )
            )
        return CandidateBoundaryResolution(
            candidate_id=candidate.candidate_id,
            candidate_title=candidate.candidate_title,
            upstream_candidate_type=candidate.candidate_type,
            candidate_status=CandidateResolutionStatus.CONFIRMED,
            should_generate_l4=True,
            primary_process=candidate.process_name or candidate.candidate_title,
            primary_t_code_or_app=candidate.primary_t_code_or_app,
            supporting_relationship_ids=relationship_ids,
            final_boundaries=final_boundaries,
            core_pages=core_pages,
            support_pages=[],
            shared_pages=shared_pages,
            excluded_pages=[],
            transition_pages=transition_pages,
            unresolved_pages=[],
            evidence_ids=evidence_ids,
            confidence=candidate.confidence,
            review_flags=candidate.review_flags,
            resolution_notes=[
                "Candidate confirmed from upstream generatable L4 decision.",
                "Overlaps are represented as transition or shared pages.",
            ],
        )

    if candidate.candidate_type == CandidateType.REJECTED_CANDIDATE:
        return CandidateBoundaryResolution(
            candidate_id=candidate.candidate_id,
            candidate_title=candidate.candidate_title,
            upstream_candidate_type=candidate.candidate_type,
            candidate_status=CandidateResolutionStatus.REJECTED,
            should_generate_l4=False,
            primary_process=None,
            primary_t_code_or_app=None,
            supporting_relationship_ids=relationship_ids,
            final_boundaries=_ranges_for_pages(
                candidate_id=candidate.candidate_id,
                pages=candidate_pages,
                range_type=BoundaryRangeType.UNRESOLVED,
                inventory=inventory,
                evidence=candidate.evidence_spans,
                rationale="Rejected upstream candidate preserved for review traceability.",
            ),
            core_pages=[],
            support_pages=[],
            shared_pages=[],
            excluded_pages=[],
            transition_pages=[],
            unresolved_pages=candidate_pages,
            evidence_ids=evidence_ids,
            confidence=candidate.confidence,
            review_flags=candidate.review_flags,
            resolution_notes=["Candidate remains rejected; no L4 boundary finalized."],
        )

    return CandidateBoundaryResolution(
        candidate_id=candidate.candidate_id,
        candidate_title=candidate.candidate_title,
        upstream_candidate_type=candidate.candidate_type,
        candidate_status=CandidateResolutionStatus.REQUIRES_REVIEW,
        should_generate_l4=False,
        primary_process=candidate.process_name,
        primary_t_code_or_app=candidate.primary_t_code_or_app,
        supporting_relationship_ids=relationship_ids,
        final_boundaries=_ranges_for_pages(
            candidate_id=candidate.candidate_id,
            pages=candidate_pages,
            range_type=BoundaryRangeType.SUPPORT,
            inventory=inventory,
            evidence=candidate.evidence_spans,
            rationale="Reference/support scope is preserved but not finalized as an L4.",
        ),
        core_pages=[],
        support_pages=candidate_pages,
        shared_pages=[],
        excluded_pages=[],
        transition_pages=[],
        unresolved_pages=[],
        evidence_ids=evidence_ids,
        confidence=candidate.confidence,
        review_flags=[
            *candidate.review_flags,
            _flag(
                ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
                "Candidate lacks approved executable boundary for generation.",
            ),
        ],
        resolution_notes=[
            "Candidate is preserved as reference/support context and requires review."
        ],
    )


def _build_page_assignments(
    *,
    inventory: DocumentInventory,
    confirmed_candidates: list[L4CandidateDetectionCandidate],
    all_candidates: list[L4CandidateDetectionCandidate],
    candidate_pages: dict[str, list[int]],
) -> list[PageAssignment]:
    confirmed_by_page = _candidate_ids_by_page(confirmed_candidates)
    support_by_page = _candidate_ids_by_page(
        [
            candidate
            for candidate in all_candidates
            if not candidate.should_generate_l4
            and candidate.candidate_type
            not in {CandidateType.REJECTED_CANDIDATE, CandidateType.NON_L4_MENTION}
        ]
    )
    rejected_by_page = _candidate_ids_by_page(
        [
            candidate
            for candidate in all_candidates
            if candidate.candidate_type
            in {CandidateType.REJECTED_CANDIDATE, CandidateType.NON_L4_MENTION}
        ]
    )
    assignments: list[PageAssignment] = []
    for page in inventory.pages:
        confirmed_ids = confirmed_by_page.get(page.page_number, [])
        support_ids = support_by_page.get(page.page_number, [])
        rejected_ids = rejected_by_page.get(page.page_number, [])
        if confirmed_ids:
            ownership = PageOwnershipType.CANDIDATE_CORE
            rationale = "Page belongs to one confirmed L4 core boundary."
            if len(confirmed_ids) > 1:
                ownership = _overlap_page_type(page, confirmed_ids, all_candidates)
                rationale = (
                    "Page is explicitly shared by multiple candidate boundaries "
                    "as transition or shared support."
                )
            candidate_ids = confirmed_ids
        elif support_ids:
            ownership = PageOwnershipType.CANDIDATE_SUPPORT
            rationale = "Page contains support or reference context for a non-generatable scope."
            candidate_ids = support_ids
        elif rejected_ids:
            ownership = PageOwnershipType.UNRESOLVED
            rationale = "Page is tied to rejected or weak candidate evidence for review."
            candidate_ids = rejected_ids
        else:
            ownership = PageOwnershipType.NOISE
            rationale = "No accepted candidate boundary claims this page."
            candidate_ids = []

        assignments.append(
            PageAssignment(
                page_number=page.page_number,
                source_unit_id=page.source_unit_id,
                ownership_type=ownership,
                candidate_ids=candidate_ids,
                evidence_ids=page.candidate_evidence_ids,
                image_ids=page.image_ids,
                image_placeholders=page.image_placeholders,
                table_ids=_table_ids_for_page(page.page_number, all_candidates),
                rationale=rationale,
                confidence=_confidence(0.82, ConfidenceLabel.HIGH, rationale),
                review_flags=[] if ownership != PageOwnershipType.UNRESOLVED else [
                    _flag(
                        ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
                        "Page ownership remains unresolved because candidate evidence is weak.",
                    )
                ],
            )
        )
    return assignments


def _ranges_for_pages(
    *,
    candidate_id: str,
    pages: list[int],
    range_type: BoundaryRangeType,
    inventory: DocumentInventory,
    evidence: list[EvidenceSpan],
    rationale: str,
) -> list[SourceBoundaryRange]:
    ranges: list[SourceBoundaryRange] = []
    for index, group in enumerate(_contiguous_groups(pages), start=1):
        page_records = [inventory.page(page) for page in group]
        known_pages = [page for page in page_records if page is not None]
        evidence_for_pages = [
            span for span in evidence if span.page_number is not None and span.page_number in group
        ]
        ranges.append(
            SourceBoundaryRange(
                range_id=f"{candidate_id}-{range_type.value}-{index}",
                range_type=range_type,
                start_page=min(group),
                end_page=max(group),
                included_pages=group,
                excluded_pages=[],
                source_unit_ids=[page.source_unit_id for page in known_pages],
                text_span_ids=[span.evidence_id for span in evidence_for_pages],
                image_ids=_unique(
                    image_id for page in known_pages for image_id in page.image_ids
                ),
                image_placeholders=_unique(
                    placeholder
                    for page in known_pages
                    for placeholder in page.image_placeholders
                ),
                table_ids=_unique(
                    span.table_reference
                    for span in evidence_for_pages
                    if span.table_reference is not None
                ),
                transition_pages=group if range_type == BoundaryRangeType.TRANSITION else [],
                shared_pages=group if range_type == BoundaryRangeType.SHARED else [],
                overlap_pages=group
                if range_type in {BoundaryRangeType.TRANSITION, BoundaryRangeType.SHARED}
                else [],
                support_only_pages=group if range_type == BoundaryRangeType.SUPPORT else [],
                unresolved_pages=group if range_type == BoundaryRangeType.UNRESOLVED else [],
                start_evidence_id=evidence_for_pages[0].evidence_id
                if evidence_for_pages
                else None,
                end_evidence_id=evidence_for_pages[-1].evidence_id
                if evidence_for_pages
                else None,
                rationale=rationale,
                confidence=_confidence(0.82, ConfidenceLabel.HIGH, rationale),
                review_flags=[],
            )
        )
    return ranges


def _candidate_pages(candidate: L4CandidateDetectionCandidate) -> list[int]:
    pages = set(candidate.source_pages)
    for hint in candidate.downstream_boundary_hints:
        pages.update(hint.included_pages)
        if hint.start_page is not None:
            pages.add(hint.start_page)
        if hint.end_page is not None:
            pages.add(hint.end_page)
    return sorted(pages)


def _page_candidate_counts(
    candidates: list[L4CandidateDetectionCandidate],
) -> dict[int, int]:
    counts: dict[int, set[str]] = defaultdict(set)
    for candidate in candidates:
        for page in _candidate_pages(candidate):
            counts[page].add(candidate.candidate_id)
    return {page: len(candidate_ids) for page, candidate_ids in counts.items()}


def _page_primary_names(
    candidates: list[L4CandidateDetectionCandidate],
) -> dict[int, set[str]]:
    names_by_page: dict[int, set[str]] = defaultdict(set)
    for candidate in candidates:
        if candidate.primary_t_code_or_app is None:
            continue
        for page in _candidate_pages(candidate):
            names_by_page[page].add(candidate.primary_t_code_or_app.name.upper())
    return dict(names_by_page)


def _candidate_ids_by_page(
    candidates: list[L4CandidateDetectionCandidate],
) -> dict[int, list[str]]:
    by_page: dict[int, set[str]] = defaultdict(set)
    for candidate in candidates:
        for page in _candidate_pages(candidate):
            by_page[page].add(candidate.candidate_id)
    return {page: sorted(candidate_ids) for page, candidate_ids in by_page.items()}


def _shared_overlap_pages(
    candidate: L4CandidateDetectionCandidate,
    overlap_pages: list[int],
    confirmed_page_primary_names: dict[int, set[str]],
) -> list[int]:
    primary_name = (
        candidate.primary_t_code_or_app.name.upper()
        if candidate.primary_t_code_or_app is not None
        else ""
    )
    return [
        page
        for page in overlap_pages
        if primary_name == "F-03" and confirmed_page_primary_names.get(page) == {"F-03"}
    ]


def _overlap_page_type(
    page: SourcePageInventory,
    candidate_ids: list[str],
    all_candidates: list[L4CandidateDetectionCandidate],
) -> PageOwnershipType:
    primary_names = {
        candidate.primary_t_code_or_app.name.upper()
        for candidate in all_candidates
        if candidate.candidate_id in candidate_ids and candidate.primary_t_code_or_app is not None
    }
    if len(primary_names) == 1 and "F-03" in primary_names:
        return PageOwnershipType.SHARED_SUPPORT
    if page.transition_phrase_count or page.process_start_indicator_count:
        return PageOwnershipType.TRANSITION
    return PageOwnershipType.TRANSITION


def _supporting_role(reference: SystemReference) -> ProcessRelationshipRole:
    name = reference.name.upper()
    if name == "FAGLL03":
        return ProcessRelationshipRole.INVESTIGATION_PROCESS
    if name in {"ZFIN60", "CFIN"}:
        return ProcessRelationshipRole.SUPPORTING_PROCESS
    if name == "FBB1":
        return ProcessRelationshipRole.SUPPORTING_PROCESS
    return ProcessRelationshipRole.SUPPORTING_PROCESS


def _relationship(
    *,
    relationship_id: str,
    reference: SystemReference,
    role: ProcessRelationshipRole,
    candidate_ids: list[str],
    evidence_ids: list[str],
    pages: list[int],
    rationale: str,
    score: float,
) -> ProcessRelationship:
    return ProcessRelationship(
        relationship_id=relationship_id,
        reference_name=reference.name,
        t_code_or_app=reference.name,
        reference_type=reference.reference_type,
        role=role,
        related_candidate_ids=sorted(set(candidate_ids)),
        evidence_ids=evidence_ids,
        source_pages=pages,
        rationale=rationale,
        confidence=_confidence(score, ConfidenceLabel.HIGH, rationale),
        review_flags=[],
    )


def _relationship_ids_by_candidate(
    relationships: list[ProcessRelationship],
) -> dict[str, list[str]]:
    by_candidate: dict[str, list[str]] = defaultdict(list)
    for relationship in relationships:
        if relationship.role == ProcessRelationshipRole.PRIMARY_PROCESS:
            continue
        for candidate_id in relationship.related_candidate_ids:
            by_candidate[candidate_id].append(relationship.relationship_id)
    return {candidate_id: sorted(ids) for candidate_id, ids in by_candidate.items()}


def _reference_pages(
    reference: SystemReference,
    all_candidates: list[L4CandidateDetectionCandidate],
) -> list[int]:
    name = reference.name.upper()
    pages: set[int] = set()
    for candidate in all_candidates:
        if any(
            name in (span.text_snippet or "").upper()
            or name in (span.image_description or "").upper()
            for span in candidate.evidence_spans
        ):
            pages.update(candidate.source_pages)
    return sorted(pages)


def _table_ids_for_page(
    page_number: int,
    candidates: list[L4CandidateDetectionCandidate],
) -> list[str]:
    return _unique(
        span.table_reference
        for candidate in candidates
        for span in candidate.evidence_spans
        if span.page_number == page_number and span.table_reference is not None
    )


def _traceability_summary(
    *,
    candidate_resolutions: list[CandidateBoundaryResolution],
    relationships: list[ProcessRelationship],
    page_assignments: list[PageAssignment],
    unassigned_pages: list[int],
) -> BoundaryTraceabilitySummary:
    confirmed = sum(
        1
        for candidate in candidate_resolutions
        if candidate.candidate_status == CandidateResolutionStatus.CONFIRMED
    )
    review_required = sum(
        1
        for candidate in candidate_resolutions
        if candidate.candidate_status == CandidateResolutionStatus.REQUIRES_REVIEW
    )
    rejected = sum(
        1
        for candidate in candidate_resolutions
        if candidate.candidate_status == CandidateResolutionStatus.REJECTED
    )
    candidate_owned_pages = {
        assignment.page_number for assignment in page_assignments if assignment.candidate_ids
    }
    overlap_pages = {
        assignment.page_number
        for assignment in page_assignments
        if len(assignment.candidate_ids) > 1
    }
    transition_pages = {
        assignment.page_number
        for assignment in page_assignments
        if assignment.ownership_type == PageOwnershipType.TRANSITION
    }
    image_ids = {image_id for assignment in page_assignments for image_id in assignment.image_ids}
    table_ids = {table_id for assignment in page_assignments for table_id in assignment.table_ids}
    return BoundaryTraceabilitySummary(
        candidate_resolution_count=len(candidate_resolutions),
        confirmed_candidate_count=confirmed,
        review_required_candidate_count=review_required,
        rejected_candidate_count=rejected,
        relationship_count=len(relationships),
        page_assignment_count=len(page_assignments),
        unassigned_page_count=len(unassigned_pages),
        pages_with_candidate_ownership_count=len(candidate_owned_pages),
        overlap_page_count=len(overlap_pages),
        transition_page_count=len(transition_pages),
        image_reference_count=len(image_ids),
        table_reference_count=len(table_ids),
        has_page_traceability=bool(page_assignments),
        has_visual_traceability=bool(image_ids),
        coverage_notes=["Every source page is assigned or explicitly unassigned."],
    )


def _global_review_flags(
    upstream_flags: list[ReviewFlag],
    candidate_resolutions: list[CandidateBoundaryResolution],
) -> list[ReviewFlag]:
    flags = list(upstream_flags)
    if any(
        candidate.candidate_status == CandidateResolutionStatus.REQUIRES_REVIEW
        for candidate in candidate_resolutions
    ):
        flags.append(
            _flag(
                ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
                "One or more candidates remain review-required after boundary analysis.",
            )
        )
    return _dedupe_flags(flags)


def _result_resolution_status(
    candidate_resolutions: list[CandidateBoundaryResolution],
) -> ResultResolutionStatus:
    if not candidate_resolutions:
        return ResultResolutionStatus.EMPTY
    confirmed = [
        candidate
        for candidate in candidate_resolutions
        if candidate.candidate_status == CandidateResolutionStatus.CONFIRMED
    ]
    review_required = [
        candidate
        for candidate in candidate_resolutions
        if candidate.candidate_status == CandidateResolutionStatus.REQUIRES_REVIEW
    ]
    if confirmed:
        return (
            ResultResolutionStatus.PARTIAL
            if review_required
            else ResultResolutionStatus.COMPLETED
        )
    return ResultResolutionStatus.REQUIRES_REVIEW


def _result_confidence(status: ResultResolutionStatus) -> ConfidenceScore:
    if status == ResultResolutionStatus.COMPLETED:
        return _confidence(0.86, ConfidenceLabel.HIGH, "Boundaries reconciled successfully.")
    if status == ResultResolutionStatus.PARTIAL:
        return _confidence(0.68, ConfidenceLabel.MEDIUM, "Some candidates require review.")
    if status == ResultResolutionStatus.EMPTY:
        return _confidence(0.78, ConfidenceLabel.HIGH, "No candidates required boundaries.")
    return _confidence(0.58, ConfidenceLabel.MEDIUM, "Result remains review-required.")


def _reconciliation_notes(
    page_assignments: list[PageAssignment],
    candidate_resolutions: list[CandidateBoundaryResolution],
) -> list[str]:
    notes: list[str] = []
    overlap_pages = [
        assignment.page_number
        for assignment in page_assignments
        if len(assignment.candidate_ids) > 1
    ]
    if overlap_pages:
        notes.append(f"Explicit overlap pages: {overlap_pages}.")
    if any(candidate.shared_pages for candidate in candidate_resolutions):
        notes.append("Nested or shared candidate pages are preserved as shared pages.")
    if any(
        candidate.candidate_status == CandidateResolutionStatus.REQUIRES_REVIEW
        for candidate in candidate_resolutions
    ):
        notes.append("Reference or weak candidates remain review-required.")
    return notes


def _evidence_ids(candidate: L4CandidateDetectionCandidate) -> list[str]:
    return [span.evidence_id for span in candidate.evidence_spans]


def _contiguous_groups(pages: list[int]) -> list[list[int]]:
    sorted_pages = sorted(set(pages))
    if not sorted_pages:
        return []
    groups: list[list[int]] = [[sorted_pages[0]]]
    for page in sorted_pages[1:]:
        if page == groups[-1][-1] + 1:
            groups[-1].append(page)
        else:
            groups.append([page])
    return groups


def _flag(code: ReviewFlagCode, message: str) -> ReviewFlag:
    return ReviewFlag(
        code=code,
        severity=IssueSeverity.WARNING,
        message=message,
        evidence_ids=[],
    )


def _dedupe_flags(flags: list[ReviewFlag]) -> list[ReviewFlag]:
    by_code: dict[ReviewFlagCode, ReviewFlag] = {}
    for flag in flags:
        by_code.setdefault(flag.code, flag)
    return list(by_code.values())


def _confidence(score: float, label: ConfidenceLabel, rationale: str) -> ConfidenceScore:
    return ConfidenceScore(score=score, label=label, rationale=rationale)


def _unique(values) -> list[str]:
    return sorted({value for value in values if isinstance(value, str) and value})


def _payload_str(payload: Mapping[str, Any], key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) and value else None


def _slug(value: str) -> str:
    return "".join(character.lower() if character.isalnum() else "-" for character in value).strip(
        "-"
    )
