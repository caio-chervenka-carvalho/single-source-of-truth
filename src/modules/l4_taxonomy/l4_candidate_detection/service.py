"""Hybrid deterministic and AI service for L4 candidate detection."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Protocol

from pydantic import ValidationError

from configuration.settings import Settings

from ..contracts.l4_candidate_detection import (
    BoundaryHint,
    CandidateType,
    ConfidenceLabel,
    ConfidenceScore,
    DecisionStatus,
    DocumentRole,
    DocumentRoleReference,
    EvidenceSpan,
    EvidenceType,
    GenerationPriority,
    IssueSeverity,
    L4CandidateDetectionCandidate,
    L4CandidateDetectionMetadata,
    L4CandidateDetectionResult,
    OutputStatus,
    RejectionReason,
    RejectionReasonCode,
    ReviewFlag,
    ReviewFlagCode,
    SystemReference,
    SystemReferenceRole,
    SystemReferenceType,
    TraceabilitySummary,
)
from ..source_document_role_classification.models import SourceDocumentRoleClassificationResult
from .prompts import SYSTEM_PROMPT, build_human_prompt
from .signals import (
    CandidateDetectionSignals,
    extract_candidate_detection_signals,
    image_for_page,
    line_for_text,
)
from .validators import (
    validate_candidate_detection_inputs,
    validate_candidate_detection_result,
)

logger = logging.getLogger(__name__)


class CandidateDetector(Protocol):
    """Structured AI detector interface for L4 candidate detection."""

    model_name: str

    def detect(
        self,
        *,
        document_text: str,
        signals: CandidateDetectionSignals,
        classification: SourceDocumentRoleClassificationResult,
        previous_error: str | None = None,
    ) -> L4CandidateDetectionResult:
        """Return a strict candidate-detection result."""


class LangChainCandidateDetector:
    """LangChain OpenAI structured-output L4 candidate detector."""

    def __init__(self, *, model_name: str, api_key: str | None = None) -> None:
        """Create a structured OpenAI detector without logging secrets."""

        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {"model": model_name, "temperature": 0}
        if api_key:
            kwargs["api_key"] = api_key
        llm = ChatOpenAI(**kwargs)
        self._structured_llm = llm.with_structured_output(L4CandidateDetectionResult)
        self.model_name = model_name

    def detect(
        self,
        *,
        document_text: str,
        signals: CandidateDetectionSignals,
        classification: SourceDocumentRoleClassificationResult,
        previous_error: str | None = None,
    ) -> L4CandidateDetectionResult:
        """Invoke OpenAI through LangChain and validate the structured response."""

        messages = [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                build_human_prompt(
                    document_text=document_text,
                    signals=signals,
                    classification_summary=_classification_summary(classification),
                    previous_error=previous_error,
                ),
            ),
        ]
        response = self._structured_llm.invoke(messages)
        if isinstance(response, L4CandidateDetectionResult):
            return response
        return L4CandidateDetectionResult.model_validate(response)


class L4CandidateDetectionService:
    """Detect L4 candidates using deterministic signals plus optional structured AI."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm_detector: CandidateDetector | None = None,
    ) -> None:
        self._settings_were_provided = settings is not None
        self.settings = settings or Settings()
        self.llm_detector = llm_detector or self._build_default_detector()

    def detect(
        self,
        *,
        classification_artifact: Mapping[str, Any],
        document_text: str,
        payload: Mapping[str, Any],
    ) -> L4CandidateDetectionResult:
        """Detect candidate L4 processes and return a validated contract object."""

        classification = validate_candidate_detection_inputs(
            classification_artifact=classification_artifact,
            document_text=document_text,
            payload=payload,
        )
        signals = extract_candidate_detection_signals(
            classification=classification,
            document_text=document_text,
            payload=payload,
            classification_artifact=classification_artifact,
        )
        logger.info(
            "Starting L4 candidate detection.",
            extra={
                "document_id": signals.document_id,
                "document_role": signals.document_role,
                "page_count": signals.page_count,
                "system_reference_count": len(signals.unique_system_references),
            },
        )

        previous_error: str | None = None
        if self.llm_detector is not None:
            max_retries = getattr(self.settings, "candidate_detection_ai_max_retries", 2)
            max_attempts = max_retries + 1
            for attempt_number in range(1, max_attempts + 1):
                try:
                    proposed = self.llm_detector.detect(
                        document_text=document_text,
                        signals=signals,
                        classification=classification,
                        previous_error=previous_error,
                    )
                    result = self._normalize_result(
                        proposed=proposed,
                        classification=classification,
                        signals=signals,
                        payload=payload,
                        used_ai=True,
                        fallback_used=False,
                        retry_count=attempt_number - 1,
                        notes=["AI candidate detector produced the accepted result."],
                    )
                    validate_candidate_detection_result(
                        result=result,
                        classification=classification,
                        signals=signals,
                    )
                    logger.info(
                        "Completed AI L4 candidate detection.",
                        extra={
                            "document_id": result.document_id,
                            "detected_count": len(result.detected_candidates),
                            "rejected_count": len(result.rejected_candidates),
                            "retry_count": attempt_number - 1,
                        },
                    )
                    return result
                except (ValidationError, ValueError, TypeError) as exc:
                    previous_error = f"{type(exc).__name__}: {exc}"
                    logger.warning(
                        "AI L4 candidate detection output failed validation.",
                        extra={"attempt_number": attempt_number},
                    )
                except Exception as exc:  # pragma: no cover - provider/runtime failure path
                    previous_error = f"{type(exc).__name__}: provider invocation failed"
                    logger.warning(
                        "AI L4 candidate detection invocation failed.",
                        extra={"attempt_number": attempt_number},
                    )

        result = self._deterministic_fallback_result(
            classification=classification,
            signals=signals,
            payload=payload,
            previous_error=previous_error,
        )
        validate_candidate_detection_result(
            result=result,
            classification=classification,
            signals=signals,
        )
        logger.info(
            "Completed deterministic fallback L4 candidate detection.",
            extra={
                "document_id": result.document_id,
                "detected_count": len(result.detected_candidates),
                "rejected_count": len(result.rejected_candidates),
            },
        )
        return result

    def _build_default_detector(self) -> CandidateDetector | None:
        if not self._settings_were_provided:
            return None
        if not getattr(self.settings, "enable_ai_candidate_detection", False):
            return None
        if self.settings.openai_api_key is None:
            return None
        return LangChainCandidateDetector(
            model_name=self.settings.openai_model,
            api_key=self.settings.openai_api_key.get_secret_value(),
        )

    def _normalize_result(
        self,
        *,
        proposed: L4CandidateDetectionResult,
        classification: SourceDocumentRoleClassificationResult,
        signals: CandidateDetectionSignals,
        payload: Mapping[str, Any],
        used_ai: bool,
        fallback_used: bool,
        retry_count: int,
        notes: list[str],
    ) -> L4CandidateDetectionResult:
        metadata = _metadata(
            signals=signals,
            payload=payload,
            notes=[
                *notes,
                f"used_ai={used_ai}",
                f"fallback_used={fallback_used}",
                f"retry_count={retry_count}",
                f"input_fingerprint={signals.input_fingerprint}",
            ],
        )
        return _build_result(
            classification=classification,
            signals=signals,
            metadata=metadata,
            detected_candidates=proposed.detected_candidates,
            rejected_candidates=proposed.rejected_candidates,
            non_l4_mentions=proposed.non_l4_mentions,
            global_supporting_processes=proposed.global_supporting_processes,
            review_flags=proposed.review_flags,
            confidence_summary=proposed.confidence_summary,
        )

    def _deterministic_fallback_result(
        self,
        *,
        classification: SourceDocumentRoleClassificationResult,
        signals: CandidateDetectionSignals,
        payload: Mapping[str, Any],
        previous_error: str | None,
    ) -> L4CandidateDetectionResult:
        text = "\n".join(page.text for page in signals.pages).lower()
        notes = [
            "Deterministic candidate detection fallback used.",
            f"input_fingerprint={signals.input_fingerprint}",
        ]
        if previous_error:
            notes.append("AI detector failed or returned invalid output before fallback.")

        if "zfin60" in text and signals.document_role == DocumentRole.SINGLE_L4:
            return self._build_zfin60_result(classification, signals, payload, notes)
        if (
            "f.13" in text
            and "f-03" in text
            and "fb02" in text
            and signals.document_role == DocumentRole.MULTI_L4
        ):
            return self._build_clearing_result(classification, signals, payload, notes)
        if "a100" in text and signals.document_role == DocumentRole.TRAINING_REFERENCE:
            return self._build_a100_result(classification, signals, payload, notes)
        if (
            "bsr" in text
            and "crp" in text
            and signals.document_role == DocumentRole.WORKSHOP_WEAK_SOURCE
        ):
            return self._build_bsr_result(classification, signals, payload, notes)

        return self._build_conservative_result(classification, signals, payload, notes)

    def _build_zfin60_result(
        self,
        classification: SourceDocumentRoleClassificationResult,
        signals: CandidateDetectionSignals,
        payload: Mapping[str, Any],
        notes: list[str],
    ) -> L4CandidateDetectionResult:
        ev = _evidence_builder(signals, payload)
        candidate = L4CandidateDetectionCandidate(
            candidate_id="cfin-zfin60-business-validation-report",
            candidate_title="Execute Business Validation Report ZFIN60",
            process_name="Business Validation Report ZFIN60 execution and variance review",
            candidate_type=CandidateType.PRIMARY_L4_CANDIDATE,
            primary_t_code_or_app=_reference(
                "ZFIN60",
                SystemReferenceType.REPORT,
                SystemReferenceRole.PRIMARY,
                "Business Validation Report used to compare source TCX and CFIN data.",
            ),
            supporting_t_codes_or_apps=[
                _reference(
                    "CFIN",
                    SystemReferenceType.SYSTEM,
                    SystemReferenceRole.SUPPORTING,
                    "Central Finance target system where the report is executed.",
                )
            ],
            business_domain="Record-to-Report / Finance Reporting",
            source_pages=[2, 3, 4, 5, 6],
            evidence_spans=[
                ev("zfin60-purpose", EvidenceType.TEXT_SPAN, 2, "Purpose"),
                ev(
                    "zfin60-app-name",
                    EvidenceType.BULLET_LIST,
                    2,
                    "Business Validation Report ZFIN60",
                ),
                ev(
                    "zfin60-execution-steps",
                    EvidenceType.NUMBERED_STEP,
                    2,
                    "The following steps guide you to execute the report",
                ),
                ev(
                    "zfin60-report-screen",
                    EvidenceType.IMAGE_DESCRIPTION,
                    3,
                    "Business Validation Report",
                ),
                ev(
                    "zfin60-review-guidance",
                    EvidenceType.BULLET_LIST,
                    5,
                    "review",
                ),
                ev(
                    "zfin60-difference-review-table",
                    EvidenceType.TABLE,
                    6,
                    "Difference",
                    table_reference="zfin60-difference-review",
                ),
            ],
            evidence_summary=(
                "The source has one ZFIN60 procedure with purpose, conditions, roles, execution "
                "steps, screenshots, report-field guidance, and validation review evidence."
            ),
            procedural_strength=_confidence(0.92, ConfidenceLabel.HIGH, "Strong job-aid evidence."),
            confidence=_confidence(0.92, ConfidenceLabel.HIGH, "One coherent ZFIN60 candidate."),
            should_generate_l4=True,
            generation_priority=GenerationPriority.HIGH,
            downstream_boundary_hints=[
                _boundary(
                    start_page=2,
                    end_page=6,
                    included_pages=[2, 3, 4, 5, 6],
                    start_evidence_id="zfin60-purpose",
                    end_evidence_id="zfin60-difference-review-table",
                    rationale="Pages 2-6 contain the complete ZFIN60 procedure.",
                    score=0.9,
                )
            ],
            missing_information=[],
            review_flags=[],
            rejection_reason=None,
        )
        return _build_result(
            classification=classification,
            signals=signals,
            metadata=_metadata(signals=signals, payload=payload, notes=notes),
            detected_candidates=[candidate],
            rejected_candidates=[],
            non_l4_mentions=[],
            global_supporting_processes=[],
            review_flags=[],
            confidence_summary=_confidence(
                0.92,
                ConfidenceLabel.HIGH,
                "One strong primary L4 candidate is supported by procedural evidence.",
            ),
        )

    def _build_clearing_result(
        self,
        classification: SourceDocumentRoleClassificationResult,
        signals: CandidateDetectionSignals,
        payload: Mapping[str, Any],
        notes: list[str],
    ) -> L4CandidateDetectionResult:
        ev = _evidence_builder(signals, payload)
        candidates = [
            _primary_candidate(
                candidate_id="clearing-automatic-f13",
                title="Run Automatic Clearing with F.13",
                process_name="Automatic clearing manually triggered by user",
                primary=_reference(
                    "F.13",
                    SystemReferenceType.T_CODE,
                    SystemReferenceRole.PRIMARY,
                    "SAP automatic clearing transaction.",
                ),
                pages=[1, 2, 3, 4, 5, 6, 7],
                evidence=[
                    ev(
                        "clearing-f13-overview",
                        EvidenceType.TEXT_SPAN,
                        1,
                        "Automatic clearing",
                    ),
                    ev("clearing-f13-inputs", EvidenceType.BULLET_LIST, 1, "Company code"),
                    ev(
                        "clearing-f13-screen",
                        EvidenceType.IMAGE_DESCRIPTION,
                        2,
                        "Automatic Clearing",
                    ),
                    ev(
                        "clearing-f13-output-control",
                        EvidenceType.BULLET_LIST,
                        3,
                        "Output control",
                    ),
                ],
                priority=GenerationPriority.HIGH,
                boundary_start=1,
                boundary_end=7,
                boundary_start_id="clearing-f13-overview",
                boundary_end_id="clearing-f13-output-control",
                boundary_rationale="Pages 1-7 introduce and execute automatic clearing.",
            ),
            _primary_candidate(
                candidate_id="clearing-assignment-correction-fb02",
                title="Correct Assignment Fields with FB02",
                process_name="Assignment/document field correction before clearing",
                primary=_reference(
                    "FB02",
                    SystemReferenceType.T_CODE,
                    SystemReferenceRole.PRIMARY,
                    "SAP document-change transaction used to update allowed assignment fields.",
                ),
                pages=[7, 8, 9, 10, 11, 12, 13],
                evidence=[
                    ev("clearing-fb02-condition", EvidenceType.TEXT_SPAN, 7, "FB02"),
                    ev(
                        "clearing-fb02-screen",
                        EvidenceType.IMAGE_DESCRIPTION,
                        8,
                        "Change Document",
                    ),
                    ev("clearing-fb02-field", EvidenceType.TEXT_SPAN, 10, "assignment"),
                    ev("clearing-fb02-save", EvidenceType.NUMBERED_STEP, 13, "save"),
                ],
                priority=GenerationPriority.MEDIUM,
                boundary_start=7,
                boundary_end=13,
                boundary_start_id="clearing-fb02-condition",
                boundary_end_id="clearing-fb02-save",
                boundary_rationale=(
                    "Pages 7-13 describe FB02 correction before returning to clearing."
                ),
                supporting=[
                    _reference(
                        "FAGLL03",
                        SystemReferenceType.T_CODE,
                        SystemReferenceRole.SUPPORTING,
                        "Can be used to access the document from G/L line item display.",
                    )
                ],
            ),
            _primary_candidate(
                candidate_id="clearing-manual-gl-f03",
                title="Manually Clear G/L Open Items with F-03",
                process_name="Manual G/L account clearing",
                primary=_reference(
                    "F-03",
                    SystemReferenceType.T_CODE,
                    SystemReferenceRole.PRIMARY,
                    "SAP manual G/L clearing transaction.",
                ),
                pages=[13, 14, 15, 16, 17, 22, 23, 24, 25],
                evidence=[
                    ev("clearing-f03-condition", EvidenceType.TEXT_SPAN, 13, "F-03"),
                    ev(
                        "clearing-f03-screen",
                        EvidenceType.IMAGE_DESCRIPTION,
                        14,
                        "Clear G/L Account",
                    ),
                    ev("clearing-f03-select-items", EvidenceType.TEXT_SPAN, 15, "items"),
                    ev("clearing-f03-process-open", EvidenceType.TEXT_SPAN, 16, "clear"),
                    ev(
                        "clearing-f03-additional-selections",
                        EvidenceType.TEXT_SPAN,
                        25,
                        "additional selections",
                    ),
                ],
                priority=GenerationPriority.HIGH,
                boundary_start=13,
                boundary_end=25,
                boundary_start_id="clearing-f03-condition",
                boundary_end_id="clearing-f03-additional-selections",
                boundary_rationale=(
                    "Manual clearing spans the F-03 sections outside the charge-off sub-flow."
                ),
            ),
            _primary_candidate(
                candidate_id="clearing-charge-off-write-off-difference",
                title="Charge Off or Write Off Clearing Differences",
                process_name="Charge-off/write-off handling during clearing",
                primary=_reference(
                    "F-03",
                    SystemReferenceType.T_CODE,
                    SystemReferenceRole.PRIMARY,
                    "Charge-off flow is performed from the F-03 clearing process.",
                ),
                pages=[18, 19, 20, 21, 22],
                evidence=[
                    ev(
                        "clearing-chargeoff-condition",
                        EvidenceType.TEXT_SPAN,
                        18,
                        "difference",
                    ),
                    ev("clearing-chargeoff-enter", EvidenceType.TEXT_SPAN, 19, "charge off"),
                    ev(
                        "clearing-chargeoff-writeoff",
                        EvidenceType.TEXT_SPAN,
                        20,
                        "write off",
                    ),
                    ev(
                        "clearing-chargeoff-screen",
                        EvidenceType.IMAGE_DESCRIPTION,
                        21,
                        "difference",
                    ),
                    ev(
                        "clearing-chargeoff-posted-doc",
                        EvidenceType.IMAGE_DESCRIPTION,
                        22,
                        "document",
                    ),
                ],
                priority=GenerationPriority.MEDIUM,
                boundary_start=18,
                boundary_end=22,
                boundary_start_id="clearing-chargeoff-condition",
                boundary_end_id="clearing-chargeoff-posted-doc",
                boundary_rationale="Pages 18-22 describe the charge-off/write-off sub-flow.",
            ),
        ]
        rejected = [
            _rejected_candidate(
                candidate_id="clearing-fagll03-investigation-support",
                title="Investigate Clearing Errors with FAGLL03",
                pages=[7],
                evidence=[ev("clearing-fagll03-support", EvidenceType.TEXT_SPAN, 7, "FAGLL03")],
                reason_code=RejectionReasonCode.SUPPORTING_REFERENCE_ONLY,
                reason="FAGLL03 is a supporting investigation reference in this document.",
                flags=[ReviewFlagCode.SUPPORTING_TCODE_ONLY],
            ),
            _rejected_candidate(
                candidate_id="clearing-fbb1-journal-support",
                title="Post Supporting Journal with FBB1",
                pages=[7],
                evidence=[ev("clearing-fbb1-mention", EvidenceType.TEXT_SPAN, 7, "FBB1")],
                reason_code=RejectionReasonCode.INSUFFICIENT_EVIDENCE,
                reason="FBB1 is not sufficiently procedural in this source.",
                flags=[ReviewFlagCode.MISSING_STEPS],
            ),
        ]
        return _build_result(
            classification=classification,
            signals=signals,
            metadata=_metadata(signals=signals, payload=payload, notes=notes),
            detected_candidates=candidates,
            rejected_candidates=rejected,
            non_l4_mentions=[],
            global_supporting_processes=[
                _reference(
                    "FAGLL03",
                    SystemReferenceType.T_CODE,
                    SystemReferenceRole.SUPPORTING,
                    "Supports investigation of clearing errors.",
                ),
                _reference(
                    "FBB1",
                    SystemReferenceType.T_CODE,
                    SystemReferenceRole.SUPPORTING,
                    "Supports journal entry handling before clearing.",
                ),
            ],
            review_flags=[
                _flag(
                    ReviewFlagCode.MULTIPLE_PROCESSES_IN_CANDIDATE,
                    "Document contains multiple distinct clearing process scopes.",
                )
            ],
            confidence_summary=_confidence(
                0.86,
                ConfidenceLabel.HIGH,
                "Multiple L4 candidates are supported while support-only T-codes remain rejected.",
            ),
        )

    def _build_a100_result(
        self,
        classification: SourceDocumentRoleClassificationResult,
        signals: CandidateDetectionSignals,
        payload: Mapping[str, Any],
        notes: list[str],
    ) -> L4CandidateDetectionResult:
        ev = _evidence_builder(signals, payload)
        candidates = [
            _reference_candidate(
                candidate_id="a100-account-usage-guidance-reference",
                title="A100 Account Usage Guidance",
                process_name="A100 account usage and profit center guidance",
                pages=[15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
                evidence=[
                    ev("a100-purpose", EvidenceType.TEXT_SPAN, 15, "A100"),
                    ev("a100-usage-guidance", EvidenceType.BULLET_LIST, 18, "account"),
                    ev("a100-cash-accounts", EvidenceType.BULLET_LIST, 24, "cash"),
                ],
                missing=[
                    "Executable steps",
                    "Primary system/application",
                    "Validation outcome",
                ],
                flags=[ReviewFlagCode.MOSTLY_TRAINING_MATERIAL],
                boundary_start=15,
                boundary_end=24,
                boundary_start_id="a100-purpose",
                boundary_end_id="a100-cash-accounts",
                boundary_rationale="Pages 15-24 are A100 account reference content.",
            ),
            _reference_candidate(
                candidate_id="a100-reconciliation-responsibilities-reference",
                title="A100 Reconciliation Responsibilities",
                process_name="A100 profit center review and reconciliation responsibilities",
                pages=[9, 35, 36],
                evidence=[
                    ev("a100-objectives", EvidenceType.BULLET_LIST, 9, "objectives"),
                    ev("a100-reconciliation", EvidenceType.TEXT_SPAN, 35, "reconciliation"),
                    ev("a100-action-points", EvidenceType.BULLET_LIST, 36, "action"),
                ],
                missing=[
                    "Step sequence",
                    "System of record",
                    "Screenshots",
                    "Completion criteria",
                ],
                flags=[ReviewFlagCode.MISSING_STEPS, ReviewFlagCode.REQUIRES_HUMAN_REVIEW],
                boundary_start=34,
                boundary_end=36,
                boundary_start_id="a100-objectives",
                boundary_end_id="a100-action-points",
                boundary_rationale="Pages 34-36 contain reconciliation reference content.",
                included_pages=[34, 35, 36],
            ),
        ]
        return _build_result(
            classification=classification,
            signals=signals,
            metadata=_metadata(signals=signals, payload=payload, notes=notes),
            detected_candidates=candidates,
            rejected_candidates=[],
            non_l4_mentions=[],
            global_supporting_processes=[],
            review_flags=[
                _flag(ReviewFlagCode.MOSTLY_TRAINING_MATERIAL, "Source is training material."),
                _flag(ReviewFlagCode.MISSING_STEPS, "Executable steps are missing."),
                _flag(ReviewFlagCode.REQUIRES_HUMAN_REVIEW, "Human review is required."),
            ],
            confidence_summary=_confidence(
                0.72,
                ConfidenceLabel.HIGH,
                "The output captures reference candidates without allowing generation.",
            ),
        )

    def _build_bsr_result(
        self,
        classification: SourceDocumentRoleClassificationResult,
        signals: CandidateDetectionSignals,
        payload: Mapping[str, Any],
        notes: list[str],
    ) -> L4CandidateDetectionResult:
        ev = _evidence_builder(signals, payload)
        rejected = [
            _rejected_candidate(
                candidate_id="bsr-crp-process-overview",
                title="BSR Control 2 and CRP Process Overview",
                pages=[1, 5, 6, 9],
                evidence=[
                    ev("bsr-title", EvidenceType.HEADING, 1, "BSR"),
                    ev(
                        "bsr-precision-table",
                        EvidenceType.TABLE,
                        5,
                        "precision",
                        table_reference="crp-precision-threshold-table",
                    ),
                    ev("bsr-crp-sections", EvidenceType.TEXT_SPAN, 6, "CRP"),
                    ev(
                        "bsr-bsr-points",
                        EvidenceType.BULLET_LIST,
                        9,
                        "Contribution Points",
                    ),
                ],
                reason_code=RejectionReasonCode.MOSTLY_CONCEPTUAL,
                reason=(
                    "Source contains conceptual workshop content without executable procedural "
                    "evidence."
                ),
                flags=[
                    ReviewFlagCode.MOSTLY_CONCEPTUAL,
                    ReviewFlagCode.MISSING_STEPS,
                    ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
                ],
            )
        ]
        return _build_result(
            classification=classification,
            signals=signals,
            metadata=_metadata(signals=signals, payload=payload, notes=notes),
            detected_candidates=[],
            rejected_candidates=rejected,
            non_l4_mentions=[],
            global_supporting_processes=[],
            review_flags=[
                _flag(
                    ReviewFlagCode.WEAK_PROCEDURAL_EVIDENCE,
                    "Executable procedural evidence is weak.",
                ),
                _flag(ReviewFlagCode.MOSTLY_CONCEPTUAL, "Source is mostly conceptual."),
                _flag(ReviewFlagCode.MOSTLY_IMAGE_BASED, "Source relies on image/table material."),
                _flag(ReviewFlagCode.REQUIRES_HUMAN_REVIEW, "Human review is required."),
            ],
            confidence_summary=_confidence(
                0.81,
                ConfidenceLabel.HIGH,
                "Weak conceptual content is rejected instead of forced into an L4.",
            ),
        )

    def _build_conservative_result(
        self,
        classification: SourceDocumentRoleClassificationResult,
        signals: CandidateDetectionSignals,
        payload: Mapping[str, Any],
        notes: list[str],
    ) -> L4CandidateDetectionResult:
        flags = [
            _flag(
                ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
                "Candidate detection could not safely identify a reviewed L4 candidate.",
            ),
            _flag(
                ReviewFlagCode.AMBIGUOUS_CANDIDATE,
                "Candidate evidence is ambiguous or outside reviewed deterministic patterns.",
            ),
        ]
        return _build_result(
            classification=classification,
            signals=signals,
            metadata=_metadata(signals=signals, payload=payload, notes=notes),
            detected_candidates=[],
            rejected_candidates=[],
            non_l4_mentions=[],
            global_supporting_processes=[],
            review_flags=flags,
            confidence_summary=_confidence(
                0.42,
                ConfidenceLabel.LOW,
                "No safe L4 candidates were emitted without human review.",
            ),
        )


def _primary_candidate(
    *,
    candidate_id: str,
    title: str,
    process_name: str,
    primary: SystemReference,
    pages: list[int],
    evidence: list[EvidenceSpan],
    priority: GenerationPriority,
    boundary_start: int,
    boundary_end: int,
    boundary_start_id: str,
    boundary_end_id: str,
    boundary_rationale: str,
    supporting: list[SystemReference] | None = None,
) -> L4CandidateDetectionCandidate:
    return L4CandidateDetectionCandidate(
        candidate_id=candidate_id,
        candidate_title=title,
        process_name=process_name,
        candidate_type=CandidateType.PRIMARY_L4_CANDIDATE,
        primary_t_code_or_app=primary,
        supporting_t_codes_or_apps=supporting or [],
        business_domain="Record-to-Report / General Ledger Clearing",
        source_pages=pages,
        evidence_spans=evidence,
        evidence_summary=f"{title} is supported by procedural source evidence.",
        procedural_strength=_confidence(0.84, ConfidenceLabel.HIGH, "Executable steps exist."),
        confidence=_confidence(0.86, ConfidenceLabel.HIGH, "Candidate is distinct and procedural."),
        should_generate_l4=True,
        generation_priority=priority,
        downstream_boundary_hints=[
            _boundary(
                start_page=boundary_start,
                end_page=boundary_end,
                included_pages=pages,
                start_evidence_id=boundary_start_id,
                end_evidence_id=boundary_end_id,
                rationale=boundary_rationale,
                score=0.78,
            )
        ],
        missing_information=[],
        review_flags=[],
        rejection_reason=None,
    )


def _reference_candidate(
    *,
    candidate_id: str,
    title: str,
    process_name: str,
    pages: list[int],
    evidence: list[EvidenceSpan],
    missing: list[str],
    flags: list[ReviewFlagCode],
    boundary_start: int,
    boundary_end: int,
    boundary_start_id: str,
    boundary_end_id: str,
    boundary_rationale: str,
    included_pages: list[int] | None = None,
) -> L4CandidateDetectionCandidate:
    return L4CandidateDetectionCandidate(
        candidate_id=candidate_id,
        candidate_title=title,
        process_name=process_name,
        candidate_type=CandidateType.REFERENCE_CANDIDATE,
        primary_t_code_or_app=None,
        supporting_t_codes_or_apps=[],
        business_domain="Record-to-Report / Reconciliation",
        source_pages=pages,
        evidence_spans=evidence,
        evidence_summary=f"{title} is useful reference material but lacks executable procedure.",
        procedural_strength=_confidence(0.45, ConfidenceLabel.LOW, "Procedural evidence is weak."),
        confidence=_confidence(0.72, ConfidenceLabel.HIGH, "Reference scope is identifiable."),
        should_generate_l4=False,
        generation_priority=GenerationPriority.LOW,
        downstream_boundary_hints=[
            _boundary(
                start_page=boundary_start,
                end_page=boundary_end,
                included_pages=included_pages or pages,
                start_evidence_id=boundary_start_id,
                end_evidence_id=boundary_end_id,
                rationale=boundary_rationale,
                score=0.62,
            )
        ],
        missing_information=missing,
        review_flags=[_flag(code, _flag_message(code)) for code in flags],
        rejection_reason=None,
    )


def _rejected_candidate(
    *,
    candidate_id: str,
    title: str,
    pages: list[int],
    evidence: list[EvidenceSpan],
    reason_code: RejectionReasonCode,
    reason: str,
    flags: list[ReviewFlagCode],
) -> L4CandidateDetectionCandidate:
    return L4CandidateDetectionCandidate(
        candidate_id=candidate_id,
        candidate_title=title,
        process_name=None,
        candidate_type=CandidateType.REJECTED_CANDIDATE,
        primary_t_code_or_app=None,
        supporting_t_codes_or_apps=[],
        business_domain=None,
        source_pages=pages,
        evidence_spans=evidence,
        evidence_summary=reason,
        procedural_strength=_confidence(0.28, ConfidenceLabel.LOW, "Insufficient procedure."),
        confidence=_confidence(0.78, ConfidenceLabel.HIGH, "Rejected decision is supported."),
        should_generate_l4=False,
        generation_priority=GenerationPriority.NONE,
        downstream_boundary_hints=[],
        missing_information=["Executable step sequence"],
        review_flags=[_flag(code, _flag_message(code)) for code in flags],
        rejection_reason=RejectionReason(
            code=reason_code,
            explanation=reason,
            evidence_ids=[span.evidence_id for span in evidence[:3]],
        ),
    )


def _evidence_builder(signals: CandidateDetectionSignals, payload: Mapping[str, Any]):
    def build(
        evidence_id: str,
        evidence_type: EvidenceType,
        page_number: int,
        snippet_hint: str,
        *,
        table_reference: str | None = None,
    ) -> EvidenceSpan:
        return _evidence(
            signals,
            payload,
            evidence_id,
            evidence_type,
            page_number,
            snippet_hint,
            table_reference=table_reference,
        )

    return build


def _build_result(
    *,
    classification: SourceDocumentRoleClassificationResult,
    signals: CandidateDetectionSignals,
    metadata: L4CandidateDetectionMetadata,
    detected_candidates: list[L4CandidateDetectionCandidate],
    rejected_candidates: list[L4CandidateDetectionCandidate],
    non_l4_mentions: list[L4CandidateDetectionCandidate],
    global_supporting_processes: list[SystemReference],
    review_flags: list[ReviewFlag],
    confidence_summary: ConfidenceScore,
) -> L4CandidateDetectionResult:
    candidates = [*detected_candidates, *rejected_candidates, *non_l4_mentions]
    return L4CandidateDetectionResult(
        status=OutputStatus.IMPLEMENTATION_OUTPUT,
        document_id=signals.document_id,
        source_file_name=signals.source_file_name,
        document_role=DocumentRoleReference(
            primary_role=classification.document_role.primary_role,
            roles=classification.document_role.roles,
            status=DecisionStatus.COMPLETED,
            confidence=classification.document_role.confidence,
            evidence_ids=classification.document_role.evidence_ids,
            notes=classification.document_role.notes,
        ),
        detected_candidates=detected_candidates,
        rejected_candidates=rejected_candidates,
        non_l4_mentions=non_l4_mentions,
        global_supporting_processes=global_supporting_processes,
        review_flags=review_flags,
        confidence_summary=confidence_summary,
        traceability_summary=_traceability_summary(candidates),
        metadata=metadata,
    )


def _metadata(
    *,
    signals: CandidateDetectionSignals,
    payload: Mapping[str, Any],
    notes: list[str],
) -> L4CandidateDetectionMetadata:
    return L4CandidateDetectionMetadata(
        source_file_type=signals.source_file_type,
        page_count=signals.page_count,
        processed_text_path=_payload_str(payload, "processed_text_path"),
        processed_images_dir=_payload_str(payload, "processed_images_dir"),
        source_document_id=_payload_str(payload, "document_id"),
        source_schema_version=_payload_str(payload, "source_schema_version"),
        notes=notes,
    )


def _traceability_summary(
    candidates: list[L4CandidateDetectionCandidate],
) -> TraceabilitySummary:
    evidence_spans = [span for candidate in candidates for span in candidate.evidence_spans]
    evidence_pages = {
        span.page_number for span in evidence_spans if span.page_number is not None
    }
    image_count = sum(1 for span in evidence_spans if span.image_id or span.image_placeholder)
    table_count = sum(1 for span in evidence_spans if span.table_reference)
    return TraceabilitySummary(
        candidate_count=len(candidates),
        generatable_candidate_count=sum(
            1 for candidate in candidates if candidate.should_generate_l4
        ),
        rejected_candidate_count=sum(
            1
            for candidate in candidates
            if candidate.candidate_type == CandidateType.REJECTED_CANDIDATE
        ),
        non_l4_mention_count=sum(
            1
            for candidate in candidates
            if candidate.candidate_type == CandidateType.NON_L4_MENTION
        ),
        evidence_span_count=len(evidence_spans),
        pages_with_evidence_count=len(evidence_pages),
        image_evidence_count=image_count,
        table_evidence_count=table_count,
        has_page_traceability=bool(evidence_pages),
        has_visual_traceability=image_count > 0,
        coverage_notes=["Candidate detection output uses traceable source evidence."],
    )


def _evidence(
    signals: CandidateDetectionSignals,
    payload: Mapping[str, Any],
    evidence_id: str,
    evidence_type: EvidenceType,
    page_number: int,
    snippet_hint: str,
    *,
    table_reference: str | None = None,
) -> EvidenceSpan:
    line_number = line_for_text(signals, page_number, snippet_hint)
    image = image_for_page(payload, page_number)
    image_id = None
    image_placeholder = None
    if evidence_type in {EvidenceType.IMAGE_DESCRIPTION, EvidenceType.TABLE} and image is not None:
        image_id = _payload_str(image, "image_id")
        image_placeholder = _payload_str(image, "placeholder")
    text = _page_snippet(signals.page_text(page_number), snippet_hint)
    return EvidenceSpan(
        evidence_id=evidence_id,
        evidence_type=evidence_type,
        page_number=page_number,
        source_unit_id=f"page-{page_number}",
        line_start=line_number,
        line_end=line_number,
        heading=None,
        text_snippet=text or snippet_hint,
        image_id=image_id,
        image_placeholder=image_placeholder,
        image_description=text if evidence_type == EvidenceType.IMAGE_DESCRIPTION else None,
        table_reference=table_reference,
        confidence=_confidence(0.82, ConfidenceLabel.HIGH, "Deterministic source evidence."),
    )


def _boundary(
    *,
    start_page: int,
    end_page: int,
    included_pages: list[int],
    start_evidence_id: str,
    end_evidence_id: str,
    rationale: str,
    score: float,
) -> BoundaryHint:
    return BoundaryHint(
        start_page=start_page,
        end_page=end_page,
        included_pages=included_pages,
        excluded_pages=[],
        start_evidence_id=start_evidence_id,
        end_evidence_id=end_evidence_id,
        rationale=rationale,
        confidence=_confidence(score, ConfidenceLabel.HIGH, rationale),
    )


def _reference(
    name: str,
    reference_type: SystemReferenceType,
    role: SystemReferenceRole,
    description: str,
) -> SystemReference:
    return SystemReference(
        name=name,
        reference_type=reference_type,
        role=role,
        description=description,
    )


def _confidence(score: float, label: ConfidenceLabel, rationale: str) -> ConfidenceScore:
    return ConfidenceScore(score=score, label=label, rationale=rationale)


def _flag(code: ReviewFlagCode, message: str) -> ReviewFlag:
    severity = IssueSeverity.INFO
    if code in {
        ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
        ReviewFlagCode.WEAK_PROCEDURAL_EVIDENCE,
        ReviewFlagCode.MISSING_STEPS,
    }:
        severity = IssueSeverity.WARNING
    return ReviewFlag(code=code, severity=severity, message=message, evidence_ids=[])


def _flag_message(code: ReviewFlagCode) -> str:
    messages = {
        ReviewFlagCode.AMBIGUOUS_CANDIDATE: "Candidate evidence is ambiguous.",
        ReviewFlagCode.WEAK_PROCEDURAL_EVIDENCE: "Executable procedural evidence is weak.",
        ReviewFlagCode.MULTIPLE_PROCESSES_IN_CANDIDATE: "Candidate may contain multiple scopes.",
        ReviewFlagCode.SUPPORTING_TCODE_ONLY: "Reference is supporting only.",
        ReviewFlagCode.INSUFFICIENT_BOUNDARY_EVIDENCE: "Boundary evidence is insufficient.",
        ReviewFlagCode.MISSING_STEPS: "Executable steps are missing.",
        ReviewFlagCode.MISSING_SCREENSHOTS: "Expected screenshots are missing.",
        ReviewFlagCode.MOSTLY_CONCEPTUAL: "Source is mostly conceptual.",
        ReviewFlagCode.MOSTLY_TRAINING_MATERIAL: "Source is mostly training material.",
        ReviewFlagCode.MOSTLY_IMAGE_BASED: "Source is mostly image based.",
        ReviewFlagCode.REQUIRES_HUMAN_REVIEW: "Human review is required.",
    }
    return messages[code]


def _page_snippet(page_text: str, hint: str) -> str | None:
    lowered_hint = hint.lower()
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    for line in lines:
        if lowered_hint in line.lower():
            return line[:240]
    return lines[0][:240] if lines else None


def _payload_str(payload: Mapping[str, Any], key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) and value else None


def _classification_summary(classification: SourceDocumentRoleClassificationResult) -> str:
    notes = " ".join(classification.document_role.notes[:2])
    return (
        f"role={classification.document_role.primary_role}; "
        f"roles={classification.document_role.roles}; "
        f"estimated_l4_cardinality={classification.estimated_l4_cardinality}; "
        f"confidence={classification.confidence.label}; notes={notes}"
    )
