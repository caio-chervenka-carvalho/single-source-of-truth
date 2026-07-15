"""Unit tests for source document role classification."""

from typing import Any

import pytest

from configuration.settings import Settings
from modules.l4_taxonomy.contracts.l4_candidate_detection import (
    ConfidenceLabel,
    ConfidenceScore,
    DocumentRole,
    ReviewFlagCode,
)
from modules.l4_taxonomy.source_document_role_classification.main import (
    classify_source_document_role,
)
from modules.l4_taxonomy.source_document_role_classification.models import (
    DeterministicDocumentSignals,
    EstimatedL4Cardinality,
    LLMRoleClassification,
)
from modules.l4_taxonomy.source_document_role_classification.signals import (
    extract_deterministic_signals,
)
from modules.l4_taxonomy.source_document_role_classification.validators import (
    validate_llm_role_decision,
    validate_llm_role_decision_against_signals,
)


class AlwaysFailsClassifier:
    model_name = "fake-openai"

    def classify(
        self,
        *,
        document_text: str,
        signals: DeterministicDocumentSignals,
        evidence_snippets: list[str],
        previous_error: str | None = None,
    ) -> LLMRoleClassification:
        raise ValueError("malformed model output")


class MalformedThenValidClassifier:
    model_name = "fake-openai"

    def __init__(self) -> None:
        self.calls = 0

    def classify(
        self,
        *,
        document_text: str,
        signals: DeterministicDocumentSignals,
        evidence_snippets: list[str],
        previous_error: str | None = None,
    ) -> LLMRoleClassification:
        self.calls += 1
        if self.calls == 1:
            return _llm_decision(DocumentRole.MULTI_L4, EstimatedL4Cardinality.ONE)
        return _llm_decision(DocumentRole.SINGLE_L4, EstimatedL4Cardinality.ONE)


class AlwaysReturnsSingleL4Classifier:
    model_name = "fake-openai"

    def __init__(self) -> None:
        self.calls = 0

    def classify(
        self,
        *,
        document_text: str,
        signals: DeterministicDocumentSignals,
        evidence_snippets: list[str],
        previous_error: str | None = None,
    ) -> LLMRoleClassification:
        self.calls += 1
        return _llm_decision(DocumentRole.SINGLE_L4, EstimatedL4Cardinality.ONE)


class AlwaysReturnsTrainingClassifier:
    model_name = "fake-openai"

    def __init__(self) -> None:
        self.calls = 0

    def classify(
        self,
        *,
        document_text: str,
        signals: DeterministicDocumentSignals,
        evidence_snippets: list[str],
        previous_error: str | None = None,
    ) -> LLMRoleClassification:
        self.calls += 1
        return _llm_decision(DocumentRole.TRAINING_REFERENCE, EstimatedL4Cardinality.UNKNOWN)


class AlwaysReturnsMultiL4Classifier:
    model_name = "fake-openai"

    def __init__(self) -> None:
        self.calls = 0

    def classify(
        self,
        *,
        document_text: str,
        signals: DeterministicDocumentSignals,
        evidence_snippets: list[str],
        previous_error: str | None = None,
    ) -> LLMRoleClassification:
        self.calls += 1
        return _llm_decision(DocumentRole.MULTI_L4, EstimatedL4Cardinality.MULTIPLE)


def test_extracts_deterministic_signals_from_procedural_text() -> None:
    text = """--- PAGE 1 ---
Job Aid
Purpose
1. Login to the application.
2. Enter the company code.
3. Select Save.
"""

    signals = extract_deterministic_signals(
        text,
        {"document_id": "doc", "source_file_name": "doc.docx", "file_type": "docx"},
    )

    assert signals.page_marker_count == 1
    assert signals.numbered_step_count == 3
    assert signals.procedural_verb_count >= 3
    assert signals.job_aid_indicator_count >= 2


def test_empty_document_text_returns_safe_unknown_result() -> None:
    result = classify_source_document_role(
        "",
        {"document_id": "empty", "source_file_name": "empty.pdf", "file_type": "pdf"},
        settings=_settings_without_ai(),
    )

    assert result.document_role.primary_role == DocumentRole.UNKNOWN
    assert result.estimated_l4_cardinality == EstimatedL4Cardinality.UNKNOWN
    assert result.metadata.fallback_used is True
    assert _has_flag(result, ReviewFlagCode.REQUIRES_HUMAN_REVIEW)


def test_missing_payload_is_handled_without_exception() -> None:
    result = classify_source_document_role(
        "--- PAGE 1 ---\nJob Aid\nPurpose\n1. Login.\n2. Select Save.",
        None,
        settings=_settings_without_ai(),
    )

    assert result.metadata.fallback_used is True
    assert result.metadata.notes
    assert _has_flag(result, ReviewFlagCode.REQUIRES_HUMAN_REVIEW)


def test_unsupported_file_type_returns_valid_reviewable_result() -> None:
    result = classify_source_document_role(
        "--- PAGE 1 ---\nReference notes with no executable procedure.",
        {"document_id": "unknown", "source_file_name": "unknown.xyz", "file_type": "xyz"},
        settings=_settings_without_ai(),
    )

    assert result.metadata.source_file_type.value == "unknown"
    assert result.document_role.primary_role == DocumentRole.UNKNOWN
    assert _has_flag(result, ReviewFlagCode.REQUIRES_HUMAN_REVIEW)


def test_many_tcode_mentions_without_procedure_are_not_multi_l4() -> None:
    text = """--- PAGE 1 ---
Reference appendix: F.13, F-03, FB02, FBB1, FAGLL03.
These are related finance transactions and reports.
"""

    result = classify_source_document_role(
        text,
        {"document_id": "refs", "source_file_name": "refs.docx", "file_type": "docx"},
        settings=_settings_without_ai(),
    )

    assert result.document_role.primary_role == DocumentRole.UNKNOWN
    assert result.estimated_l4_cardinality == EstimatedL4Cardinality.UNKNOWN
    assert _has_flag(result, ReviewFlagCode.SUPPORTING_TCODE_ONLY)
    assert _has_flag(result, ReviewFlagCode.MISSING_STEPS)


def test_procedural_steps_without_tcode_can_be_single_l4() -> None:
    text = """--- PAGE 1 ---
Job Aid
Purpose
The following steps guide the user through account review.
1. Login to the application.
2. Enter the company code.
3. Review the results.
4. Select Save.
"""

    result = classify_source_document_role(
        text,
        {"document_id": "procedure", "source_file_name": "procedure.docx", "file_type": "docx"},
        settings=_settings_without_ai(),
    )

    assert result.document_role.primary_role == DocumentRole.SINGLE_L4
    assert result.estimated_l4_cardinality == EstimatedL4Cardinality.ONE


def test_missing_page_markers_are_flagged() -> None:
    result = classify_source_document_role(
        "Job Aid\nPurpose\n1. Login.\n2. Enter data.\n3. Select Save.",
        {"document_id": "no-pages", "source_file_name": "no-pages.docx", "file_type": "docx"},
        settings=_settings_without_ai(),
    )

    assert result.metadata.fallback_used is True
    assert _has_flag(result, ReviewFlagCode.REQUIRES_HUMAN_REVIEW)
    assert any(
        signal.name == "source_quality_issues" and signal.present
        for signal in result.role_signals
    )


def test_conflicting_signals_return_reviewable_result() -> None:
    text = """--- PAGE 1 ---
Training agenda for participants.
Course module objectives and practice exercise.
Job Aid
Purpose
1. Login to the application.
2. Enter the values.
"""

    result = classify_source_document_role(
        text,
        {"document_id": "conflict", "source_file_name": "conflict.pptx", "file_type": "pptx"},
        settings=_settings_without_ai(),
    )

    assert result.document_role.primary_role in {
        DocumentRole.UNKNOWN,
        DocumentRole.TRAINING_REFERENCE,
        DocumentRole.SINGLE_L4,
    }
    assert result.status.value == "implementation_output"


def test_ai_validation_failure_retries_and_accepts_repaired_output() -> None:
    classifier = MalformedThenValidClassifier()

    result = classify_source_document_role(
        "--- PAGE 1 ---\nJob Aid\nPurpose\n1. Login.\n2. Select Save.",
        {"document_id": "retry", "source_file_name": "retry.docx", "file_type": "docx"},
        settings=Settings(enable_ai_classification=True, classification_ai_max_retries=1),
        llm_classifier=classifier,
    )

    assert classifier.calls == 2
    assert result.document_role.primary_role == DocumentRole.SINGLE_L4
    assert result.metadata.used_ai is True
    assert result.metadata.fallback_used is False
    assert result.metadata.retry_count == 1


def test_ai_failure_uses_deterministic_fallback_without_leaking_exception() -> None:
    result = classify_source_document_role(
        "--- PAGE 1 ---\nJob Aid\nPurpose\n1. Login.\n2. Select Save.",
        {"document_id": "fallback", "source_file_name": "fallback.docx", "file_type": "docx"},
        settings=Settings(enable_ai_classification=True, classification_ai_max_retries=1),
        llm_classifier=AlwaysFailsClassifier(),
    )

    assert result.document_role.primary_role == DocumentRole.SINGLE_L4
    assert result.metadata.used_ai is False
    assert result.metadata.fallback_used is True
    assert result.metadata.notes


def test_validator_rejects_inconsistent_structured_model_output() -> None:
    decision = _llm_decision(DocumentRole.MULTI_L4, EstimatedL4Cardinality.ONE)

    with pytest.raises(ValueError, match="multi_l4"):
        validate_llm_role_decision(decision)


def test_validator_rejects_training_reference_with_zero_cardinality() -> None:
    decision = _llm_decision(DocumentRole.TRAINING_REFERENCE, EstimatedL4Cardinality.ZERO)

    with pytest.raises(ValueError, match="training_reference"):
        validate_llm_role_decision(decision)


def test_validator_rejects_ai_single_l4_when_multi_l4_signals_are_strong() -> None:
    signals = extract_deterministic_signals(
        _multi_l4_like_text(),
        {"document_id": "multi", "source_file_name": "multi.docx", "file_type": "docx"},
    )
    decision = _llm_decision(DocumentRole.SINGLE_L4, EstimatedL4Cardinality.ONE)

    with pytest.raises(ValueError, match="multi_l4 signals"):
        validate_llm_role_decision_against_signals(decision, signals)


def test_validator_rejects_ai_training_when_workshop_signals_are_strong() -> None:
    signals = extract_deterministic_signals(
        _workshop_like_text(),
        {"document_id": "workshop", "source_file_name": "workshop.pptx", "file_type": "pptx"},
    )
    decision = _llm_decision(DocumentRole.TRAINING_REFERENCE, EstimatedL4Cardinality.UNKNOWN)

    with pytest.raises(ValueError, match="workshop_weak_source signals"):
        validate_llm_role_decision_against_signals(decision, signals)


def test_validator_rejects_ai_multi_l4_when_single_l4_signals_are_strong() -> None:
    signals = extract_deterministic_signals(
        _single_l4_like_text(),
        {"document_id": "single", "source_file_name": "single.pdf", "file_type": "pdf"},
    )
    decision = _llm_decision(DocumentRole.MULTI_L4, EstimatedL4Cardinality.MULTIPLE)

    with pytest.raises(ValueError, match="single_l4 signals"):
        validate_llm_role_decision_against_signals(decision, signals)


def test_ai_single_l4_conflict_with_multi_l4_signals_falls_back() -> None:
    classifier = AlwaysReturnsSingleL4Classifier()

    result = classify_source_document_role(
        _multi_l4_like_text(),
        {"document_id": "multi", "source_file_name": "multi.docx", "file_type": "docx"},
        settings=Settings(enable_ai_classification=True, classification_ai_max_retries=1),
        llm_classifier=classifier,
    )

    assert classifier.calls == 2
    assert result.document_role.primary_role == DocumentRole.MULTI_L4
    assert result.estimated_l4_cardinality == EstimatedL4Cardinality.MULTIPLE
    assert result.metadata.used_ai is False
    assert result.metadata.fallback_used is True


def test_ai_multi_l4_conflict_with_single_l4_signals_falls_back() -> None:
    classifier = AlwaysReturnsMultiL4Classifier()

    result = classify_source_document_role(
        _single_l4_like_text(),
        {"document_id": "single", "source_file_name": "single.pdf", "file_type": "pdf"},
        settings=Settings(enable_ai_classification=True, classification_ai_max_retries=1),
        llm_classifier=classifier,
    )

    assert classifier.calls == 2
    assert result.document_role.primary_role == DocumentRole.SINGLE_L4
    assert result.estimated_l4_cardinality == EstimatedL4Cardinality.ONE
    assert result.metadata.used_ai is False
    assert result.metadata.fallback_used is True


def test_ai_training_conflict_with_workshop_signals_falls_back() -> None:
    classifier = AlwaysReturnsTrainingClassifier()

    result = classify_source_document_role(
        _workshop_like_text(),
        {"document_id": "workshop", "source_file_name": "workshop.pptx", "file_type": "pptx"},
        settings=Settings(enable_ai_classification=True, classification_ai_max_retries=1),
        llm_classifier=classifier,
    )

    assert classifier.calls == 2
    assert result.document_role.primary_role == DocumentRole.WORKSHOP_WEAK_SOURCE
    assert result.estimated_l4_cardinality == EstimatedL4Cardinality.ZERO
    assert result.metadata.used_ai is False
    assert result.metadata.fallback_used is True


def test_result_schema_shape_is_stable() -> None:
    result = classify_source_document_role(
        "--- PAGE 1 ---\nJob Aid\nPurpose\n1. Login.\n2. Select Save.",
        {"document_id": "schema", "source_file_name": "schema.docx", "file_type": "docx"},
        settings=_settings_without_ai(),
    )

    data = result.model_dump(mode="json")
    assert data["schema_version"] == "source_document_role_classification.v1"
    assert data["document_role"]["primary_role"] == "single_l4"
    assert data["classification_evidence"]
    assert data["role_signals"]


def _llm_decision(
    role: DocumentRole,
    cardinality: EstimatedL4Cardinality,
) -> LLMRoleClassification:
    return LLMRoleClassification(
        primary_role=role,
        roles=[role],
        estimated_l4_cardinality=cardinality,
        confidence=ConfidenceScore(score=0.85, label=ConfidenceLabel.HIGH, rationale="Fake."),
        evidence_summary="Fake structured classifier output.",
        review_flag_codes=[],
    )


def _settings_without_ai() -> Settings:
    return Settings(enable_ai_classification=False)


def _has_flag(result: Any, code: ReviewFlagCode) -> bool:
    return any(flag.code == code for flag in result.review_flags)


def _single_l4_like_text() -> str:
    return """--- PAGE 1 ---
Job Aid
Title: Business Validation Report ZFIN60
Purpose
App Name
Business Validation Report ZFIN60
Process for Executing the Business Validation Report ZFIN60
1. Login to CFIN.
2. Click Business Validation Report ZFIN60.
[IMAGE BLOCK]
Image type: screenshot
--- PAGE 2 ---
3. Enter Company Code.
4. Enter Profit Center.
5. Select Execute.
[IMAGE BLOCK]
Image type: screenshot
--- PAGE 3 ---
6. Review the ZFIN60 report output.
7. Validate the differences and export the report.
"""


def _multi_l4_like_text() -> str:
    return """--- PAGE 1 ---
Job Aid for clearing in SAP.
In order to run automatic clearing outside of batch jobs.
Automatic clearing via F.13 t-code.
Go into t-code F.13.
Enter company code.
Enter GL account.
[IMAGE BLOCK]
Image type: screenshot
--- PAGE 2 ---
Manual clearing by a user via F-03 t-code.
To clear manually, enter the document number.
Select the line items and save.
[IMAGE BLOCK]
Image type: screenshot
--- PAGE 3 ---
If assignment fields need correction, use FB02.
The following steps change assignment fields.
To change the assignment field, double click the document line.
Enter the corrected assignment and save.
[IMAGE BLOCK]
Image type: screenshot
--- PAGE 4 ---
Charge off or write off differences during clearing.
Run F-03 and post the difference.
[IMAGE BLOCK]
Image type: screenshot
"""


def _workshop_like_text() -> str:
    return """--- PAGE 1 ---
BSR Control 2 and CRP Process
[IMAGE BLOCK]
Image type: logo
--- PAGE 2 ---
CRP Sections
Provides information about important items and internal control issues.
Analytical review with the objective of detecting material misstatements.
--- PAGE 3 ---
BSR Process Contribution Points
Preparer and approver are responsible for classifying items as correct or unknown.
Analyze balance variances according to account nature.
Action plan description detailed and accurate.
Q&A
"""
