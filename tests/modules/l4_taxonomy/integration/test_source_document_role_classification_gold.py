"""Gold-scenario tests for source document role classification."""

import json
from pathlib import Path

import pytest

from configuration.settings import Settings
from modules.l4_taxonomy.contracts.l4_candidate_detection import (
    ConfidenceLabel,
    ConfidenceScore,
    DocumentRole,
    L4CandidateDetectionResult,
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

REPO_ROOT = Path(__file__).resolve().parents[4]
INPUT_ROOT = REPO_ROOT / "input_examples" / "l4_candidate_detection"
GOLD_ROOT = REPO_ROOT / "gold_outputs" / "l4_candidate_detection"

SCENARIOS = [
    pytest.param(
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
        GOLD_ROOT / "single_l4" / "cfin_zfin60_job_aid.expected.json",
        EstimatedL4Cardinality.ONE,
        set(),
        id="single_l4_zfin60",
    ),
    pytest.param(
        INPUT_ROOT / "multi_l4" / "Clearing job aids",
        GOLD_ROOT / "multi_l4" / "clearing_job_aids.expected.json",
        EstimatedL4Cardinality.MULTIPLE,
        {ReviewFlagCode.MULTIPLE_PROCESSES_IN_CANDIDATE},
        id="multi_l4_clearing",
    ),
    pytest.param(
        INPUT_ROOT / "training_reference" / "A100 slide deck",
        GOLD_ROOT / "training_reference" / "a100_slide_deck.expected.json",
        EstimatedL4Cardinality.UNKNOWN,
        {
            ReviewFlagCode.MOSTLY_TRAINING_MATERIAL,
            ReviewFlagCode.MISSING_STEPS,
            ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
        },
        id="training_reference_a100",
    ),
    pytest.param(
        INPUT_ROOT / "workshop_weak_source" / "BSR – Control 2 & CRP Process",
        GOLD_ROOT / "workshop_weak_source" / "bsr_control_2_crp_process.expected.json",
        EstimatedL4Cardinality.ZERO,
        {
            ReviewFlagCode.WEAK_PROCEDURAL_EVIDENCE,
            ReviewFlagCode.MOSTLY_CONCEPTUAL,
            ReviewFlagCode.MOSTLY_IMAGE_BASED,
            ReviewFlagCode.REQUIRES_HUMAN_REVIEW,
        },
        id="workshop_weak_source_bsr_crp",
    ),
]


class GoldRoleClassifier:
    """Mock OpenAI classifier returning reviewed gold role decisions."""

    model_name = "fake-openai"

    def __init__(
        self,
        gold: L4CandidateDetectionResult,
        cardinality: EstimatedL4Cardinality,
    ) -> None:
        self.gold = gold
        self.cardinality = cardinality

    def classify(
        self,
        *,
        document_text: str,
        signals: DeterministicDocumentSignals,
        evidence_snippets: list[str],
        previous_error: str | None = None,
    ) -> LLMRoleClassification:
        return LLMRoleClassification(
            primary_role=self.gold.document_role.primary_role,
            roles=self.gold.document_role.roles,
            estimated_l4_cardinality=self.cardinality,
            confidence=self.gold.document_role.confidence,
            evidence_summary=self.gold.document_role.confidence.rationale or "Gold role decision.",
            review_flag_codes=[flag.code for flag in self.gold.review_flags],
        )


class RepeatedWrongRoleClassifier:
    """Mock classifier that repeats the bad live-AI decision until fallback is required."""

    model_name = "fake-openai"

    def __init__(
        self,
        role: DocumentRole,
        cardinality: EstimatedL4Cardinality,
    ) -> None:
        self.role = role
        self.cardinality = cardinality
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
        return LLMRoleClassification(
            primary_role=self.role,
            roles=[self.role],
            estimated_l4_cardinality=self.cardinality,
            confidence=ConfidenceScore(
                score=0.95,
                label=ConfidenceLabel.VERY_HIGH,
                rationale="Wrong but well-formed live-AI-style response.",
            ),
            evidence_summary="Wrong but well-formed live-AI-style response.",
            review_flag_codes=[],
        )


@pytest.mark.parametrize(
    ("input_dir", "gold_path", "expected_cardinality", "required_flags"),
    SCENARIOS,
)
def test_gold_scenario_document_role_classification_matches_business_decision(
    input_dir: Path,
    gold_path: Path,
    expected_cardinality: EstimatedL4Cardinality,
    required_flags: set[ReviewFlagCode],
) -> None:
    text = (input_dir / "text.txt").read_text(errors="replace")
    payload = json.loads((input_dir / "payload.json").read_text())
    gold = L4CandidateDetectionResult.model_validate_json(gold_path.read_text())

    result = classify_source_document_role(
        text,
        payload,
        settings=Settings(enable_ai_classification=True, classification_ai_max_retries=1),
        llm_classifier=GoldRoleClassifier(gold, expected_cardinality),
    )

    assert result.document_role.primary_role == gold.document_role.primary_role
    assert result.document_role.roles == gold.document_role.roles
    assert result.estimated_l4_cardinality == expected_cardinality
    assert result.document_id == gold.document_id
    assert result.source_file_name == gold.source_file_name
    assert result.metadata.page_count == gold.metadata.page_count
    assert result.metadata.used_ai is True
    assert result.metadata.fallback_used is False
    assert not hasattr(result, "detected_candidates")
    assert required_flags.issubset({flag.code for flag in result.review_flags})


@pytest.mark.parametrize(
    ("input_dir", "wrong_role", "wrong_cardinality", "expected_role", "expected_cardinality"),
    [
        pytest.param(
            INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
            DocumentRole.MULTI_L4,
            EstimatedL4Cardinality.MULTIPLE,
            DocumentRole.SINGLE_L4,
            EstimatedL4Cardinality.ONE,
            id="zfin60_multi_l4_ai_regression",
        ),
        pytest.param(
            INPUT_ROOT / "multi_l4" / "Clearing job aids",
            DocumentRole.SINGLE_L4,
            EstimatedL4Cardinality.ONE,
            DocumentRole.MULTI_L4,
            EstimatedL4Cardinality.MULTIPLE,
            id="clearing_single_l4_ai_regression",
        ),
        pytest.param(
            INPUT_ROOT / "workshop_weak_source" / "BSR – Control 2 & CRP Process",
            DocumentRole.TRAINING_REFERENCE,
            EstimatedL4Cardinality.UNKNOWN,
            DocumentRole.WORKSHOP_WEAK_SOURCE,
            EstimatedL4Cardinality.ZERO,
            id="bsr_training_ai_regression",
        ),
    ],
)
def test_bad_live_ai_role_decisions_fall_back_to_signal_guardrails(
    input_dir: Path,
    wrong_role: DocumentRole,
    wrong_cardinality: EstimatedL4Cardinality,
    expected_role: DocumentRole,
    expected_cardinality: EstimatedL4Cardinality,
) -> None:
    text = (input_dir / "text.txt").read_text(errors="replace")
    payload = json.loads((input_dir / "payload.json").read_text())
    classifier = RepeatedWrongRoleClassifier(wrong_role, wrong_cardinality)

    result = classify_source_document_role(
        text,
        payload,
        settings=Settings(enable_ai_classification=True, classification_ai_max_retries=1),
        llm_classifier=classifier,
    )

    assert classifier.calls == 2
    assert result.document_role.primary_role == expected_role
    assert result.estimated_l4_cardinality == expected_cardinality
    assert result.metadata.used_ai is False
    assert result.metadata.fallback_used is True


def test_expected_normalized_role_labels_are_used() -> None:
    assert DocumentRole.SINGLE_L4.value == "single_l4"
    assert DocumentRole.MULTI_L4.value == "multi_l4"
    assert DocumentRole.WORKSHOP_WEAK_SOURCE.value == "workshop_weak_source"
