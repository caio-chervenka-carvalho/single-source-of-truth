"""Business validators for source document role classification."""

from ..contracts.l4_candidate_detection import ConfidenceLabel, DocumentRole, SourceFileType
from .models import (
    DeterministicDocumentSignals,
    EstimatedL4Cardinality,
    LLMRoleClassification,
)


def validate_llm_role_decision(decision: LLMRoleClassification) -> None:
    """Validate business consistency in a structured LLM role decision."""

    if decision.primary_role == DocumentRole.SINGLE_L4:
        if decision.estimated_l4_cardinality not in {
            EstimatedL4Cardinality.ONE,
            EstimatedL4Cardinality.UNKNOWN,
        }:
            raise ValueError("single_l4 must have one or unknown estimated_l4_cardinality.")
    if decision.primary_role == DocumentRole.MULTI_L4:
        if decision.estimated_l4_cardinality != EstimatedL4Cardinality.MULTIPLE:
            raise ValueError("multi_l4 must have multiple estimated_l4_cardinality.")
    if decision.primary_role == DocumentRole.TRAINING_REFERENCE:
        if decision.estimated_l4_cardinality != EstimatedL4Cardinality.UNKNOWN:
            raise ValueError("training_reference must preserve unknown L4 cardinality.")
    if decision.primary_role == DocumentRole.WORKSHOP_WEAK_SOURCE:
        if decision.estimated_l4_cardinality == EstimatedL4Cardinality.MULTIPLE:
            raise ValueError("workshop_weak_source cannot estimate multiple clean L4s.")
    if decision.primary_role == DocumentRole.UNKNOWN:
        if decision.confidence.label in {ConfidenceLabel.HIGH, ConfidenceLabel.VERY_HIGH}:
            raise ValueError("unknown role cannot have high confidence.")


def validate_llm_role_decision_against_signals(
    decision: LLMRoleClassification,
    signals: DeterministicDocumentSignals,
) -> None:
    """Reject well-formed AI decisions that contradict strong deterministic signals."""

    if _has_strong_single_l4_signals(signals) and decision.primary_role == DocumentRole.MULTI_L4:
        raise ValueError(
            "AI decision conflicts with strong single_l4 signals: one dominant app/report, "
            "numbered procedural evidence, screenshots, and no distinct procedure boundaries."
        )

    if _has_strong_multi_l4_signals(signals) and decision.primary_role != DocumentRole.MULTI_L4:
        raise ValueError(
            "AI decision conflicts with strong multi_l4 signals: multiple system references, "
            "repeated procedure scopes, high procedural density, and screenshots."
        )

    if (
        _has_strong_workshop_weak_source_signals(signals)
        and decision.primary_role != DocumentRole.WORKSHOP_WEAK_SOURCE
    ):
        raise ValueError(
            "AI decision conflicts with strong workshop_weak_source signals: PowerPoint source, "
            "weak procedural evidence, no numbered steps, and high conceptual/workshop density."
        )


def _has_strong_single_l4_signals(signals: DeterministicDocumentSignals) -> bool:
    return (
        signals.source_file_type != SourceFileType.PPTX
        and signals.job_aid_indicator_count >= 2
        and 1 <= len(signals.unique_system_references) <= 2
        and signals.procedural_verb_count >= 8
        and (signals.numbered_step_count >= 2 or signals.screenshot_image_count >= 2)
        and signals.repeated_procedure_heading_count <= 2
        and signals.action_phrase_count <= 2
        and signals.training_indicator_count < 6
    )


def _has_strong_multi_l4_signals(signals: DeterministicDocumentSignals) -> bool:
    return (
        signals.job_aid_indicator_count >= 1
        and len(signals.unique_system_references) >= 3
        and signals.procedural_verb_count >= 10
        and signals.screenshot_image_count >= 3
        and signals.action_phrase_count >= 3
        and (signals.repeated_procedure_heading_count >= 3 or signals.action_phrase_count >= 3)
    )


def _has_strong_workshop_weak_source_signals(signals: DeterministicDocumentSignals) -> bool:
    return (
        signals.source_file_type == SourceFileType.PPTX
        and signals.numbered_step_count == 0
        and signals.screenshot_image_count == 0
        and signals.procedural_verb_count <= 4
        and (
            signals.workshop_indicator_count >= 2
            or (
                signals.conceptual_indicator_count >= 6
                and signals.training_indicator_count < 6
            )
        )
    )
