"""Model invariant tests for the L4 candidate detection contract."""

import pytest
from pydantic import ValidationError

from modules.l4_taxonomy.contracts.l4_candidate_detection import (
    CandidateType,
    ConfidenceLabel,
    ConfidenceScore,
    DecisionStatus,
    DocumentRole,
    DocumentRoleReference,
    EvidenceSpan,
    EvidenceType,
    GenerationPriority,
    L4CandidateDetectionCandidate,
    L4CandidateDetectionMetadata,
    L4CandidateDetectionResult,
    OutputStatus,
    RejectionReason,
    RejectionReasonCode,
    SourceFileType,
    SystemReferenceRole,
    TCodeReference,
    TraceabilitySummary,
)


def confidence(label: ConfidenceLabel = ConfidenceLabel.HIGH) -> ConfidenceScore:
    return ConfidenceScore(score=0.86, label=label, rationale="Contract test confidence.")


def evidence_span(evidence_id: str = "evidence-001") -> EvidenceSpan:
    return EvidenceSpan(
        evidence_id=evidence_id,
        evidence_type=EvidenceType.NUMBERED_STEP,
        page_number=1,
        source_unit_id="page-1",
        text_snippet="Enter F-03 and process the clearing difference.",
        confidence=confidence(),
    )


def document_role() -> DocumentRoleReference:
    return DocumentRoleReference(
        primary_role=DocumentRole.SINGLE_L4,
        roles=[DocumentRole.SINGLE_L4],
        status=DecisionStatus.COMPLETED,
        confidence=confidence(),
        evidence_ids=["evidence-001"],
        notes=[],
    )


def metadata() -> L4CandidateDetectionMetadata:
    return L4CandidateDetectionMetadata(
        source_file_type=SourceFileType.DOCX,
        page_count=2,
        processed_text_path="Processed/text.txt",
        processed_images_dir="Processed/images",
        source_document_id="test-document",
        source_schema_version=None,
        notes=[],
    )


def traceability_summary(
    *,
    candidate_count: int = 1,
    generatable_candidate_count: int = 1,
    rejected_candidate_count: int = 0,
    non_l4_mention_count: int = 0,
    evidence_span_count: int = 1,
) -> TraceabilitySummary:
    return TraceabilitySummary(
        candidate_count=candidate_count,
        generatable_candidate_count=generatable_candidate_count,
        rejected_candidate_count=rejected_candidate_count,
        non_l4_mention_count=non_l4_mention_count,
        evidence_span_count=evidence_span_count,
        pages_with_evidence_count=1 if evidence_span_count else 0,
        image_evidence_count=0,
        table_evidence_count=0,
        has_page_traceability=bool(evidence_span_count),
        has_visual_traceability=False,
        coverage_notes=[],
    )


def charge_off_candidate(candidate_id: str = "charge-off") -> L4CandidateDetectionCandidate:
    return L4CandidateDetectionCandidate(
        candidate_id=candidate_id,
        candidate_title="Charge Off or Write Off Clearing Differences",
        process_name="Charge-off/write-off handling during clearing",
        candidate_type=CandidateType.PRIMARY_L4_CANDIDATE,
        primary_t_code_or_app=TCodeReference(
            name="F-03",
            role=SystemReferenceRole.PRIMARY,
            description="Charge-off flow is performed from the F-03 clearing process.",
        ),
        supporting_t_codes_or_apps=[],
        business_domain="Record-to-Report",
        source_pages=[1],
        evidence_spans=[evidence_span()],
        evidence_summary="The candidate has direct procedural evidence.",
        procedural_strength=confidence(),
        confidence=confidence(),
        should_generate_l4=True,
        generation_priority=GenerationPriority.MEDIUM,
        downstream_boundary_hints=[],
        missing_information=[],
        review_flags=[],
        rejection_reason=None,
    )


def result_with(
    detected: list[L4CandidateDetectionCandidate],
    rejected: list[L4CandidateDetectionCandidate] | None = None,
) -> L4CandidateDetectionResult:
    rejected = rejected or []
    return L4CandidateDetectionResult(
        status=OutputStatus.CONTRACT_EXAMPLE,
        document_id="test-document",
        source_file_name="test.docx",
        document_role=document_role(),
        detected_candidates=detected,
        rejected_candidates=rejected,
        non_l4_mentions=[],
        global_supporting_processes=[],
        review_flags=[],
        confidence_summary=confidence(),
        traceability_summary=traceability_summary(
            candidate_count=len(detected) + len(rejected),
            generatable_candidate_count=sum(candidate.should_generate_l4 for candidate in detected),
            rejected_candidate_count=len(rejected),
            evidence_span_count=sum(
                len(candidate.evidence_spans) for candidate in [*detected, *rejected]
            ),
        ),
        metadata=metadata(),
    )


def test_accepts_charge_off_write_off_as_own_l4_candidate() -> None:
    result = result_with([charge_off_candidate()])

    candidate = result.detected_candidates[0]
    assert candidate.candidate_id == "charge-off"
    assert candidate.should_generate_l4 is True
    assert candidate.primary_t_code_or_app is not None
    assert candidate.primary_t_code_or_app.name == "F-03"


def test_candidate_ids_are_unique_across_result_buckets() -> None:
    rejected = L4CandidateDetectionCandidate(
        candidate_id="duplicate-id",
        candidate_title="Support-only mention",
        process_name=None,
        candidate_type=CandidateType.REJECTED_CANDIDATE,
        primary_t_code_or_app=None,
        supporting_t_codes_or_apps=[],
        business_domain=None,
        source_pages=[1],
        evidence_spans=[evidence_span("rejected-evidence")],
        evidence_summary="Rejected support-only mention.",
        procedural_strength=confidence(ConfidenceLabel.LOW),
        confidence=confidence(ConfidenceLabel.MEDIUM),
        should_generate_l4=False,
        generation_priority=GenerationPriority.NONE,
        downstream_boundary_hints=[],
        missing_information=[],
        review_flags=[],
        rejection_reason=RejectionReason(
            code=RejectionReasonCode.SUPPORTING_REFERENCE_ONLY,
            explanation="Support-only mention.",
            evidence_ids=["rejected-evidence"],
        ),
    )

    with pytest.raises(ValidationError, match="Candidate IDs must be unique"):
        result_with([charge_off_candidate("duplicate-id")], rejected=[rejected])


def test_should_generate_l4_requires_evidence() -> None:
    with pytest.raises(ValidationError, match="evidence_spans"):
        L4CandidateDetectionCandidate(
            candidate_id="missing-evidence",
            candidate_title="Missing Evidence Candidate",
            process_name="Missing evidence",
            candidate_type=CandidateType.PRIMARY_L4_CANDIDATE,
            primary_t_code_or_app=TCodeReference(name="F-03", role=SystemReferenceRole.PRIMARY),
            supporting_t_codes_or_apps=[],
            business_domain="Record-to-Report",
            source_pages=[1],
            evidence_spans=[],
            evidence_summary="Invalid fixture.",
            procedural_strength=confidence(),
            confidence=confidence(),
            should_generate_l4=True,
            generation_priority=GenerationPriority.MEDIUM,
            downstream_boundary_hints=[],
            missing_information=[],
            review_flags=[],
            rejection_reason=None,
        )


def test_rejected_candidate_requires_rejection_reason() -> None:
    with pytest.raises(ValidationError, match="rejection_reason"):
        L4CandidateDetectionCandidate(
            candidate_id="missing-reason",
            candidate_title="Rejected Candidate",
            process_name=None,
            candidate_type=CandidateType.REJECTED_CANDIDATE,
            primary_t_code_or_app=None,
            supporting_t_codes_or_apps=[],
            business_domain=None,
            source_pages=[1],
            evidence_spans=[evidence_span("rejection-evidence")],
            evidence_summary="Rejected but lacks reason.",
            procedural_strength=confidence(ConfidenceLabel.LOW),
            confidence=confidence(ConfidenceLabel.MEDIUM),
            should_generate_l4=False,
            generation_priority=GenerationPriority.NONE,
            downstream_boundary_hints=[],
            missing_information=[],
            review_flags=[],
            rejection_reason=None,
        )


def test_evidence_span_requires_source_mapping() -> None:
    with pytest.raises(ValidationError, match="EvidenceSpan must include"):
        EvidenceSpan(
            evidence_id="unmapped",
            evidence_type=EvidenceType.TEXT_SPAN,
            text_snippet="No source mapping.",
            confidence=confidence(),
        )
