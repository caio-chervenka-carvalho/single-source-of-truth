"""Source document role classification service."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Protocol, TypedDict

from pydantic import ValidationError

from configuration.settings import Settings

from ..contracts.l4_candidate_detection import (
    ConfidenceLabel,
    ConfidenceScore,
    DecisionStatus,
    DocumentRole,
    DocumentRoleReference,
    IssueSeverity,
    OutputStatus,
    ReviewFlag,
    ReviewFlagCode,
    SourceFileType,
)
from .models import (
    DeterministicDocumentSignals,
    EstimatedL4Cardinality,
    LLMRoleClassification,
    RoleSignal,
    RoleSignalCategory,
    SourceDocumentRoleClassificationMetadata,
    SourceDocumentRoleClassificationResult,
)
from .prompts import SYSTEM_PROMPT, build_human_prompt
from .signals import build_classification_evidence, extract_deterministic_signals
from .validators import (
    validate_llm_role_decision,
    validate_llm_role_decision_against_signals,
)

logger = logging.getLogger(__name__)


class RoleClassifier(Protocol):
    """AI role classifier interface used by the graph."""

    model_name: str

    def classify(
        self,
        *,
        document_text: str,
        signals: DeterministicDocumentSignals,
        evidence_snippets: list[str],
        previous_error: str | None = None,
    ) -> LLMRoleClassification:
        """Classify a document role and return a strict Pydantic object."""


class ClassificationGraphState(TypedDict, total=False):
    """LangGraph state for source document role classification."""

    document_text: str
    payload: Mapping[str, Any] | None
    signals: DeterministicDocumentSignals
    evidence: list
    role_signals: list[RoleSignal]
    llm_output: LLMRoleClassification
    llm_error: str
    retry_count: int
    final_result: SourceDocumentRoleClassificationResult


class LangChainRoleClassifier:
    """LangChain OpenAI structured-output classifier."""

    def __init__(self, *, model_name: str, api_key: str | None = None) -> None:
        """Create a LangChain OpenAI classifier without logging secrets."""

        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {"model": model_name, "temperature": 0}
        if api_key:
            kwargs["api_key"] = api_key
        llm = ChatOpenAI(**kwargs)
        self._structured_llm = llm.with_structured_output(LLMRoleClassification)
        self.model_name = model_name

    def classify(
        self,
        *,
        document_text: str,
        signals: DeterministicDocumentSignals,
        evidence_snippets: list[str],
        previous_error: str | None = None,
    ) -> LLMRoleClassification:
        """Invoke OpenAI through LangChain and validate the structured response."""

        messages = [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                build_human_prompt(
                    document_text=document_text,
                    signals=signals,
                    evidence_snippets=evidence_snippets,
                    previous_error=previous_error,
                ),
            ),
        ]
        response = self._structured_llm.invoke(messages)
        if isinstance(response, LLMRoleClassification):
            return response
        return LLMRoleClassification.model_validate(response)


class SourceDocumentRoleClassificationService:
    """Hybrid deterministic and AI service for classifying source document roles."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm_classifier: RoleClassifier | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.llm_classifier = llm_classifier or self._build_default_classifier()
        self._graph = self._build_graph()

    def classify(
        self,
        *,
        document_text: str,
        payload: Mapping[str, Any] | None = None,
    ) -> SourceDocumentRoleClassificationResult:
        """Classify the complete source document role and fail safely."""

        logger.info("Starting source document role classification.")
        try:
            state = self._graph.invoke({"document_text": document_text, "payload": payload})
            result = state["final_result"]
            logger.info(
                "Completed source document role classification.",
                extra={
                    "document_role": result.document_role.primary_role,
                    "confidence_label": result.confidence.label,
                    "fallback_used": result.metadata.fallback_used,
                },
            )
            return result
        except Exception as exc:  # pragma: no cover - final fail-safe path
            logger.exception("Classification graph failed; using emergency deterministic fallback.")
            return self._emergency_fallback(document_text=document_text, payload=payload, error=exc)

    def _build_default_classifier(self) -> RoleClassifier | None:
        if not self.settings.enable_ai_classification:
            return None
        if self.settings.openai_api_key is None:
            return None
        return LangChainRoleClassifier(
            model_name=self.settings.openai_model,
            api_key=self.settings.openai_api_key.get_secret_value(),
        )

    def _build_graph(self):
        from langgraph.graph import END, StateGraph

        graph = StateGraph(ClassificationGraphState)
        graph.add_node("extract_signals", self._extract_signals_node)
        graph.add_node("classify_with_llm", self._classify_with_llm_node)
        graph.add_node("repair_or_retry", self._repair_or_retry_node)
        graph.add_node("finalize", self._finalize_node)

        graph.set_entry_point("extract_signals")
        graph.add_edge("extract_signals", "classify_with_llm")
        graph.add_conditional_edges(
            "classify_with_llm",
            self._route_after_llm,
            {"retry": "repair_or_retry", "finalize": "finalize"},
        )
        graph.add_edge("repair_or_retry", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile()

    def _extract_signals_node(self, state: ClassificationGraphState) -> ClassificationGraphState:
        document_text = state.get("document_text", "")
        payload = state.get("payload")
        signals = extract_deterministic_signals(document_text, payload)
        evidence = build_classification_evidence(document_text, signals)
        logger.info(
            "Calculated deterministic source role signals.",
            extra={
                "document_id": signals.document_id,
                "page_count": signals.page_count,
                "system_reference_count": len(signals.unique_system_references),
            },
        )
        return {
            **state,
            "signals": signals,
            "evidence": evidence,
            "role_signals": self._build_role_signals(
                signals,
                {span.evidence_id for span in evidence},
            ),
            "retry_count": 0,
        }

    def _classify_with_llm_node(self, state: ClassificationGraphState) -> ClassificationGraphState:
        if self.llm_classifier is None:
            return {**state, "llm_error": "AI classifier unavailable."}
        try:
            llm_output = self.llm_classifier.classify(
                document_text=state.get("document_text", ""),
                signals=state["signals"],
                evidence_snippets=self._evidence_snippets(state["evidence"]),
            )
            validate_llm_role_decision(llm_output)
            validate_llm_role_decision_against_signals(llm_output, state["signals"])
            logger.info("AI source role classification completed.")
            return {**state, "llm_output": llm_output, "llm_error": ""}
        except (ValidationError, ValueError, TypeError) as exc:
            logger.warning("AI source role classification output failed validation.")
            return {**state, "llm_error": f"{type(exc).__name__}: {exc}"}
        except Exception as exc:  # pragma: no cover - provider/runtime failure path
            logger.warning("AI source role classification invocation failed.")
            return {**state, "llm_error": f"{type(exc).__name__}: provider invocation failed"}

    def _repair_or_retry_node(self, state: ClassificationGraphState) -> ClassificationGraphState:
        if self.llm_classifier is None:
            return state
        retry_count = state.get("retry_count", 0) + 1
        try:
            llm_output = self.llm_classifier.classify(
                document_text=state.get("document_text", ""),
                signals=state["signals"],
                evidence_snippets=self._evidence_snippets(state["evidence"]),
                previous_error=state.get("llm_error"),
            )
            validate_llm_role_decision(llm_output)
            validate_llm_role_decision_against_signals(llm_output, state["signals"])
            logger.info("AI source role classification repair completed.")
            return {
                **state,
                "llm_output": llm_output,
                "llm_error": "",
                "retry_count": retry_count,
            }
        except (ValidationError, ValueError, TypeError) as exc:
            logger.warning("AI source role classification repair failed validation.")
            return {
                **state,
                "llm_error": f"{type(exc).__name__}: {exc}",
                "retry_count": retry_count,
            }
        except Exception as exc:  # pragma: no cover - provider/runtime failure path
            logger.warning("AI source role classification repair invocation failed.")
            return {
                **state,
                "llm_error": f"{type(exc).__name__}: provider repair failed",
                "retry_count": retry_count,
            }

    def _route_after_llm(self, state: ClassificationGraphState) -> str:
        if state.get("llm_output") is not None:
            return "finalize"
        if state.get("retry_count", 0) < self.settings.classification_ai_max_retries:
            return "retry"
        return "finalize"

    def _finalize_node(self, state: ClassificationGraphState) -> ClassificationGraphState:
        llm_output = state.get("llm_output")
        if llm_output is None:
            llm_output = self._deterministic_decision(state["signals"])
            fallback_used = True
            used_ai = False
            logger.info("Using deterministic fallback for source role classification.")
        else:
            fallback_used = False
            used_ai = True

        result = self._build_result(
            signals=state["signals"],
            evidence=state["evidence"],
            role_signals=state["role_signals"],
            decision=llm_output,
            payload=state.get("payload"),
            used_ai=used_ai,
            fallback_used=fallback_used,
            retry_count=state.get("retry_count", 0),
            llm_error=state.get("llm_error"),
        )
        return {**state, "final_result": result}

    def _build_result(
        self,
        *,
        signals: DeterministicDocumentSignals,
        evidence: list,
        role_signals: list[RoleSignal],
        decision: LLMRoleClassification,
        payload: Mapping[str, Any] | None,
        used_ai: bool,
        fallback_used: bool,
        retry_count: int,
        llm_error: str | None,
    ) -> SourceDocumentRoleClassificationResult:
        evidence_ids = [span.evidence_id for span in evidence]
        flags = self._review_flags_for_decision(decision, signals, evidence_ids)
        notes = []
        if llm_error and fallback_used:
            notes.append(
                "AI classifier failed or returned invalid output; deterministic fallback used."
            )
        if signals.malformed_payload:
            notes.append("Payload was missing or malformed.")
        if signals.missing_page_markers:
            notes.append("Page markers were missing from processed text.")

        role_reference = DocumentRoleReference(
            primary_role=decision.primary_role,
            roles=decision.roles,
            status=DecisionStatus.ABSTAINED
            if decision.primary_role == DocumentRole.UNKNOWN
            else DecisionStatus.COMPLETED,
            confidence=decision.confidence,
            evidence_ids=evidence_ids[:5],
            notes=[decision.evidence_summary],
        )

        metadata = SourceDocumentRoleClassificationMetadata(
            source_file_type=signals.source_file_type,
            page_count=signals.page_count,
            processed_text_path=_payload_str(payload, "processed_text_path"),
            processed_images_dir=_payload_str(payload, "processed_images_dir"),
            source_document_id=_payload_str(payload, "document_id"),
            source_schema_version=_payload_str(payload, "source_schema_version"),
            used_ai=used_ai,
            fallback_used=fallback_used,
            ai_model_name=(
                self.llm_classifier.model_name if used_ai and self.llm_classifier else None
            ),
            retry_count=retry_count,
            notes=notes,
        )

        return SourceDocumentRoleClassificationResult(
            status=OutputStatus.IMPLEMENTATION_OUTPUT,
            document_id=signals.document_id,
            source_file_name=signals.source_file_name,
            document_role=role_reference,
            confidence=decision.confidence,
            classification_evidence=evidence,
            role_signals=role_signals,
            estimated_l4_cardinality=decision.estimated_l4_cardinality,
            review_flags=flags,
            metadata=metadata,
        )

    def _deterministic_decision(
        self,
        signals: DeterministicDocumentSignals,
    ) -> LLMRoleClassification:
        if signals.text_length == 0:
            return _decision(
                role=DocumentRole.UNKNOWN,
                cardinality=EstimatedL4Cardinality.UNKNOWN,
                score=0.2,
                label=ConfidenceLabel.LOW,
                rationale="No usable source text was supplied.",
                flags=[ReviewFlagCode.REQUIRES_HUMAN_REVIEW, ReviewFlagCode.MISSING_STEPS],
            )

        if _is_training_reference(signals):
            return _decision(
                role=DocumentRole.TRAINING_REFERENCE,
                cardinality=EstimatedL4Cardinality.UNKNOWN,
                score=0.86,
                label=ConfidenceLabel.HIGH,
                rationale=(
                    "Training indicators dominate the source; useful L4 context may exist but "
                    "requires downstream analysis or review."
                ),
                flags=[
                    ReviewFlagCode.MOSTLY_TRAINING_MATERIAL,
                    ReviewFlagCode.MISSING_STEPS,
                    ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
                ],
            )

        if _is_workshop_weak_source(signals):
            return _decision(
                role=DocumentRole.WORKSHOP_WEAK_SOURCE,
                cardinality=EstimatedL4Cardinality.ZERO,
                score=0.84,
                label=ConfidenceLabel.HIGH,
                rationale="Conceptual or workshop-style source with weak executable procedure.",
                flags=[
                    ReviewFlagCode.WEAK_PROCEDURAL_EVIDENCE,
                    ReviewFlagCode.MOSTLY_CONCEPTUAL,
                    ReviewFlagCode.MOSTLY_IMAGE_BASED,
                    ReviewFlagCode.MISSING_STEPS,
                    ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
                ],
            )

        if _is_multi_l4(signals):
            return _decision(
                role=DocumentRole.MULTI_L4,
                roles=[DocumentRole.MULTI_L4, DocumentRole.SINGLE_L4],
                cardinality=EstimatedL4Cardinality.MULTIPLE,
                score=0.88,
                label=ConfidenceLabel.HIGH,
                rationale="The source contains multiple distinct procedural scopes.",
                flags=[ReviewFlagCode.MULTIPLE_PROCESSES_IN_CANDIDATE],
            )

        if _is_single_l4(signals):
            return _decision(
                role=DocumentRole.SINGLE_L4,
                cardinality=EstimatedL4Cardinality.ONE,
                score=0.9,
                label=ConfidenceLabel.HIGH,
                rationale="The source presents one coherent procedural job-aid scope.",
                flags=[],
            )

        if signals.system_reference_mention_count >= 3:
            return _decision(
                role=DocumentRole.UNKNOWN,
                cardinality=EstimatedL4Cardinality.UNKNOWN,
                score=0.42,
                label=ConfidenceLabel.LOW,
                rationale=(
                    "The source has system references but insufficient procedural evidence to "
                    "classify cardinality safely."
                ),
                flags=[
                    ReviewFlagCode.SUPPORTING_TCODE_ONLY,
                    ReviewFlagCode.MISSING_STEPS,
                    ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
                ],
            )

        return _decision(
            role=DocumentRole.UNKNOWN,
            cardinality=EstimatedL4Cardinality.UNKNOWN,
            score=0.38,
            label=ConfidenceLabel.LOW,
            rationale="Document-level role evidence is insufficient or conflicting.",
            flags=[ReviewFlagCode.AMBIGUOUS_CANDIDATE, ReviewFlagCode.REQUIRES_HUMAN_REVIEW],
        )

    def _review_flags_for_decision(
        self,
        decision: LLMRoleClassification,
        signals: DeterministicDocumentSignals,
        evidence_ids: list[str],
    ) -> list[ReviewFlag]:
        codes = set(decision.review_flag_codes)
        if decision.primary_role == DocumentRole.TRAINING_REFERENCE:
            codes.update(
                {
                    ReviewFlagCode.MOSTLY_TRAINING_MATERIAL,
                    ReviewFlagCode.MISSING_STEPS,
                    ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
                }
            )
        if decision.primary_role == DocumentRole.WORKSHOP_WEAK_SOURCE:
            codes.update(
                {
                    ReviewFlagCode.WEAK_PROCEDURAL_EVIDENCE,
                    ReviewFlagCode.MOSTLY_CONCEPTUAL,
                    ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
                }
            )
            if signals.image_block_count >= 3 or signals.payload_image_count >= 3:
                codes.add(ReviewFlagCode.MOSTLY_IMAGE_BASED)
            if signals.numbered_step_count == 0:
                codes.add(ReviewFlagCode.MISSING_STEPS)
        if decision.primary_role == DocumentRole.MULTI_L4:
            codes.add(ReviewFlagCode.MULTIPLE_PROCESSES_IN_CANDIDATE)
        if signals.malformed_payload or signals.missing_page_markers:
            codes.add(ReviewFlagCode.REQUIRES_HUMAN_REVIEW)
        if signals.system_reference_mention_count >= 3 and signals.procedural_verb_count < 4:
            codes.update({ReviewFlagCode.SUPPORTING_TCODE_ONLY, ReviewFlagCode.MISSING_STEPS})

        return [_flag(code, evidence_ids) for code in sorted(codes, key=str)]

    def _build_role_signals(
        self,
        signals: DeterministicDocumentSignals,
        evidence_ids: set[str],
    ) -> list[RoleSignal]:
        def ids(*candidates: str) -> list[str]:
            return [candidate for candidate in candidates if candidate in evidence_ids]

        return [
            RoleSignal(
                category=RoleSignalCategory.PROCEDURAL_DENSITY,
                name="procedural_verb_density",
                present=signals.procedural_verb_count > 0,
                count=signals.procedural_verb_count,
                score=min(signals.procedural_verb_count / 25, 1.0),
                rationale="Counts executable verbs such as enter, select, run, execute, and save.",
                evidence_ids=ids("evidence-procedural-action"),
            ),
            RoleSignal(
                category=RoleSignalCategory.OPERATIONAL_ACTIONS,
                name="distinct_operational_action_indicators",
                present=(
                    signals.action_phrase_count > 0
                    or signals.repeated_procedure_heading_count > 0
                ),
                count=signals.action_phrase_count + signals.repeated_procedure_heading_count,
                score=min(
                    (signals.action_phrase_count + signals.repeated_procedure_heading_count) / 8,
                    1.0,
                ),
                rationale="Looks for repeated action phrases and procedure headings.",
                evidence_ids=ids("evidence-procedural-action", "evidence-job-aid-indicator"),
            ),
            RoleSignal(
                category=RoleSignalCategory.SYSTEM_REFERENCES,
                name="system_reference_mentions",
                present=signals.system_reference_mention_count > 0,
                count=signals.system_reference_mention_count,
                score=min(len(signals.unique_system_references) / 6, 1.0),
                rationale="Counts unique systems, reports, and transaction-like references.",
                evidence_ids=ids("evidence-system-reference"),
            ),
            RoleSignal(
                category=RoleSignalCategory.NUMBERED_INSTRUCTIONS,
                name="numbered_steps",
                present=signals.numbered_step_count > 0,
                count=signals.numbered_step_count,
                score=min(signals.numbered_step_count / 8, 1.0),
                rationale="Counts explicit numbered procedural steps.",
                evidence_ids=ids("evidence-numbered-step"),
            ),
            RoleSignal(
                category=RoleSignalCategory.SCREENSHOTS,
                name="instructional_screenshots",
                present=signals.screenshot_image_count > 0,
                count=signals.screenshot_image_count,
                score=min(signals.screenshot_image_count / 10, 1.0),
                rationale="Counts screenshots connected to extracted source content.",
                evidence_ids=ids("evidence-screenshot-indicator"),
            ),
            RoleSignal(
                category=RoleSignalCategory.TRAINING_INDICATORS,
                name="training_language",
                present=signals.training_indicator_count > 0,
                count=signals.training_indicator_count,
                score=min(signals.training_indicator_count / 12, 1.0),
                rationale="Counts training, participant, agenda, course, and practice language.",
                evidence_ids=ids("evidence-training-indicator"),
            ),
            RoleSignal(
                category=RoleSignalCategory.WORKSHOP_INDICATORS,
                name="workshop_language",
                present=signals.workshop_indicator_count > 0,
                count=signals.workshop_indicator_count,
                score=min(signals.workshop_indicator_count / 5, 1.0),
                rationale="Counts workshop, Q&A, discussion, and contribution-point language.",
                evidence_ids=ids("evidence-workshop-indicator"),
            ),
            RoleSignal(
                category=RoleSignalCategory.CONCEPTUAL_DENSITY,
                name="conceptual_language",
                present=signals.conceptual_indicator_count > 0,
                count=signals.conceptual_indicator_count,
                score=min(signals.conceptual_indicator_count / 10, 1.0),
                rationale="Counts policy, control, overview, responsibility, and conceptual terms.",
                evidence_ids=ids("evidence-conceptual-indicator"),
            ),
            RoleSignal(
                category=RoleSignalCategory.SOURCE_QUALITY,
                name="source_quality_issues",
                present=signals.malformed_payload
                or signals.missing_page_markers
                or signals.unsupported_file_type,
                count=sum(
                    [
                        signals.malformed_payload,
                        signals.missing_page_markers,
                        signals.unsupported_file_type,
                    ]
                ),
                score=0.0
                if not (
                    signals.malformed_payload
                    or signals.missing_page_markers
                    or signals.unsupported_file_type
                )
                else 1.0,
                rationale="Tracks missing payload, missing page markers, or unknown file type.",
                evidence_ids=ids("evidence-source-quality"),
            ),
        ]

    def _emergency_fallback(
        self,
        *,
        document_text: str,
        payload: Mapping[str, Any] | None,
        error: Exception,
    ) -> SourceDocumentRoleClassificationResult:
        signals = extract_deterministic_signals(document_text, payload)
        evidence = build_classification_evidence(document_text, signals)
        decision = self._deterministic_decision(signals)
        return self._build_result(
            signals=signals,
            evidence=evidence,
            role_signals=self._build_role_signals(signals, {span.evidence_id for span in evidence}),
            decision=decision,
            payload=payload,
            used_ai=False,
            fallback_used=True,
            retry_count=0,
            llm_error=f"{type(error).__name__}: graph failure",
        )

    def _evidence_snippets(self, evidence: list) -> list[str]:
        return [
            f"{span.evidence_id} p{span.page_number or '?'}: {span.text_snippet or ''}"
            for span in evidence
        ]


def _decision(
    *,
    role: DocumentRole,
    cardinality: EstimatedL4Cardinality,
    score: float,
    label: ConfidenceLabel,
    rationale: str,
    flags: list[ReviewFlagCode],
    roles: list[DocumentRole] | None = None,
) -> LLMRoleClassification:
    return LLMRoleClassification(
        primary_role=role,
        roles=roles or [role],
        estimated_l4_cardinality=cardinality,
        confidence=ConfidenceScore(score=score, label=label, rationale=rationale),
        evidence_summary=rationale,
        review_flag_codes=flags,
    )


def _is_training_reference(signals: DeterministicDocumentSignals) -> bool:
    return (
        signals.training_indicator_count >= 6
        and signals.source_file_type == SourceFileType.PPTX
        and signals.numbered_step_count == 0
    )


def _is_workshop_weak_source(signals: DeterministicDocumentSignals) -> bool:
    return (
        signals.source_file_type == SourceFileType.PPTX
        and signals.numbered_step_count == 0
        and signals.training_indicator_count < 6
        and (
            signals.workshop_indicator_count >= 1
            or signals.conceptual_indicator_count >= 5
            or signals.procedural_verb_count < 4
        )
    )


def _is_multi_l4(signals: DeterministicDocumentSignals) -> bool:
    return (
        signals.job_aid_indicator_count >= 1
        and len(signals.unique_system_references) >= 3
        and signals.procedural_verb_count >= 10
        and signals.action_phrase_count >= 3
        and (signals.repeated_procedure_heading_count >= 3 or signals.action_phrase_count >= 3)
    )


def _is_single_l4(signals: DeterministicDocumentSignals) -> bool:
    return (
        signals.job_aid_indicator_count >= 2
        and len(signals.unique_system_references) <= 2
        and (
            signals.numbered_step_count >= 2
            or signals.procedural_verb_count >= 8
            or signals.screenshot_image_count >= 2
        )
    )


def _flag(code: ReviewFlagCode, evidence_ids: list[str]) -> ReviewFlag:
    severity = IssueSeverity.INFO
    if code in {
        ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
        ReviewFlagCode.WEAK_PROCEDURAL_EVIDENCE,
        ReviewFlagCode.MISSING_STEPS,
    }:
        severity = IssueSeverity.WARNING
    messages = {
        ReviewFlagCode.AMBIGUOUS_CANDIDATE: "Document role evidence is ambiguous.",
        ReviewFlagCode.WEAK_PROCEDURAL_EVIDENCE: "Executable procedural evidence is weak.",
        ReviewFlagCode.MULTIPLE_PROCESSES_IN_CANDIDATE: (
            "Document appears to contain multiple procedural scopes."
        ),
        ReviewFlagCode.SUPPORTING_TCODE_ONLY: (
            "System references appear unsupported by executable procedure."
        ),
        ReviewFlagCode.INSUFFICIENT_BOUNDARY_EVIDENCE: "Boundary evidence is insufficient.",
        ReviewFlagCode.MISSING_STEPS: "Executable step sequence is missing or incomplete.",
        ReviewFlagCode.MISSING_SCREENSHOTS: "Expected process screenshots are missing.",
        ReviewFlagCode.MOSTLY_CONCEPTUAL: "Source is mostly conceptual or reference material.",
        ReviewFlagCode.MOSTLY_TRAINING_MATERIAL: "Source is primarily training material.",
        ReviewFlagCode.MOSTLY_IMAGE_BASED: "Source relies heavily on non-procedural images.",
        ReviewFlagCode.REQUIRES_HUMAN_REVIEW: "Human review is required before downstream use.",
    }
    return ReviewFlag(
        code=code,
        severity=severity,
        message=messages[code],
        evidence_ids=evidence_ids[:3],
    )


def _payload_str(payload: Mapping[str, Any] | None, key: str) -> str | None:
    if not isinstance(payload, Mapping):
        return None
    value = payload.get(key)
    return value if isinstance(value, str) and value else None
