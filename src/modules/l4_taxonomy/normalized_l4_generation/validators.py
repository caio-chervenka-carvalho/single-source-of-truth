"""Input and output validators for normalized L4 generation."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..contracts.l4_candidate_detection import IssueSeverity
from ..contracts.normalized_l4_generation import (
    CoverageItem,
    CoverageStatus,
    L4DocumentStatus,
    NormalizedL4Document,
    NormalizedL4ReviewFlag,
    NormalizedL4ReviewFlagCode,
    QualityValidation,
    ValidationCheckResult,
    ValidationCheckStatus,
    ValidationFinding,
)
from ..contracts.support_context_and_l4_generation_plan import (
    SourceTraceability,
    SupportContextAndL4PlanResult,
)
from .ai_models import NormalizedL4AIOutput
from .exceptions import (
    NormalizedL4GenerationInputError,
    NormalizedL4GenerationValidationError,
)
from .inventory import (
    CandidateGenerationPackage,
    is_l4_instructional_image,
    is_reference_guide_package,
)

SUPPORT_SECTION_HEADINGS = {
    "appendix",
    "concept",
    "concepts",
    "exceptions",
    "exceptions and troubleshooting",
    "general concepts",
    "purpose",
    "reference",
    "references",
    "roles and responsibilities",
    "sub-process general concepts",
    "sub process general concepts",
    "support information",
    "troubleshooting",
}
MARKDOWN_SUBHEADING_PATTERN = re.compile(r"^\s{0,3}#{2,6}\s+(?P<title>.+?)\s*$", re.MULTILINE)
SOURCE_REFERENCE_PATTERNS = (
    re.compile(
        r"\bsource\s+(?:document|file|evidence|context|material|artifact|page|excerpt|text|content)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bprovided\s+(?:evidence|source|document|file|context|excerpt|material)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bsupplied\s+(?:evidence|source|document|file|context|excerpt|page excerpt|material)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:the\s+)?source\s+(?:states?|indicates?|identifies?|directs?|mentions?|does\s+not|doesn't|did\s+not|includes?|shows?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bevidence\s+(?:does\s+not|doesn't|did\s+not|is\s+missing|does\s+not\s+include|does\s+not\s+identify)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bpage\s+excerpt\b", re.IGNORECASE),
)


class ParsedNormalizedL4GenerationInputs(BaseModel):
    """Validated inputs for one normalized L4 generation run."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    plan_result: SupportContextAndL4PlanResult
    diagnostics: dict[str, Any]
    page_count: int = Field(ge=1)
    diagnostics_input_fingerprint: str | None = None


def validate_normalized_l4_generation_inputs(
    *,
    generation_plan_artifact: Mapping[str, Any],
    generation_diagnostics_artifact: Mapping[str, Any],
    document_text: str,
    payload: Mapping[str, Any],
) -> ParsedNormalizedL4GenerationInputs:
    """Validate public inputs before AI generation."""

    if not isinstance(generation_plan_artifact, Mapping) or not generation_plan_artifact:
        raise NormalizedL4GenerationInputError("generation_plan_artifact is required.")
    if (
        generation_plan_artifact.get("schema_version")
        != "support_context_and_l4_generation_plan.v1"
    ):
        raise NormalizedL4GenerationInputError(
            "generation_plan_artifact must use support_context_and_l4_generation_plan.v1."
        )
    if not isinstance(generation_diagnostics_artifact, Mapping):
        raise NormalizedL4GenerationInputError("generation_diagnostics_artifact is required.")
    if not isinstance(document_text, str) or not document_text.strip():
        raise NormalizedL4GenerationInputError("document_text must be a non-empty string.")
    if not isinstance(payload, Mapping) or not payload:
        raise NormalizedL4GenerationInputError("payload must be a non-empty mapping.")

    try:
        plan_result = SupportContextAndL4PlanResult.model_validate(generation_plan_artifact)
    except ValidationError as exc:
        raise NormalizedL4GenerationInputError(
            "generation_plan_artifact does not match the approved planning contract."
        ) from exc

    errors: list[str] = []
    _validate_diagnostics_consistency(plan_result, generation_diagnostics_artifact, errors)
    _validate_payload_consistency(plan_result, payload, errors)
    page_count = _payload_int(payload, "page_count") or plan_result.metadata.page_count
    if page_count < 1:
        errors.append("A valid positive page_count is required.")
    if errors:
        raise NormalizedL4GenerationInputError("; ".join(errors))

    return ParsedNormalizedL4GenerationInputs(
        plan_result=plan_result,
        diagnostics=dict(generation_diagnostics_artifact),
        page_count=page_count,
        diagnostics_input_fingerprint=_diagnostics_str(
            generation_diagnostics_artifact, "input_fingerprint"
        ),
    )


def validate_generated_document(
    *,
    document: NormalizedL4Document,
    package: CandidateGenerationPackage,
) -> None:
    """Validate final normalized L4 document against its candidate package."""

    errors: list[str] = []
    plan = package.generation_plan
    if document.candidate_id != plan.candidate_id:
        errors.append("document candidate_id must match generation plan.")
    if document.generation_plan_id != plan.plan_id:
        errors.append("document generation_plan_id must match generation plan.")
    if document.source_document_id != package.document_id:
        errors.append("document source_document_id must match source plan.")
    if document.source_file_name != package.source_file_name:
        errors.append("document source_file_name must match source plan.")
    if document.l4_information.primary_action != (plan.primary_action or plan.proposed_title):
        errors.append("document primary_action must match generation plan primary action.")

    known_image_ids = set(package.image_inventory)
    if set(document.l4_information.images) - known_image_ids:
        errors.append("document image registry cannot reference unknown payload image_ids.")
    planned_image_ids = {image.image_id for image in package.planned_images}
    document_image_ids = set(document.l4_information.images)
    if document_image_ids - planned_image_ids:
        errors.append("document image registry cannot include images outside the candidate plan.")

    if document.document_status == L4DocumentStatus.READY_FOR_DOCX:
        if any(flag.severity == IssueSeverity.ERROR for flag in document.review_flags):
            errors.append("ready_for_docx documents cannot contain error-severity flags.")
        if not document.quality_validation.validation_passed:
            errors.append("ready_for_docx documents require passing quality validation.")

    if errors:
        raise NormalizedL4GenerationValidationError("; ".join(sorted(set(errors))))


def build_quality_validation(
    *,
    ai_output: NormalizedL4AIOutput,
    package: CandidateGenerationPackage,
    normalized_text: str,
    repair_attempt_count: int,
) -> tuple[QualityValidation, list[NormalizedL4ReviewFlag]]:
    """Run deterministic quality checks over AI normalized content."""

    coverage_report, completeness_findings = _validate_completeness(
        ai_output=ai_output,
        package=package,
    )
    groundedness_findings = _validate_groundedness(ai_output=ai_output)
    procedure_findings = _validate_procedure_integrity(
        ai_output=ai_output,
        package=package,
        normalized_text=normalized_text,
    )
    separation_findings = _validate_l4_support_section_separation(
        package=package,
        normalized_text=normalized_text,
    )
    source_reference_findings = _validate_user_facing_source_references(
        ai_output=ai_output,
        package=package,
    )
    reference_guide_findings = _validate_reference_guide_mode(package=package)
    procedure_findings = [
        *procedure_findings,
        *separation_findings,
        *source_reference_findings,
        *reference_guide_findings,
    ]
    image_findings = _validate_image_placement(
        ai_output=ai_output,
        package=package,
        normalized_text=normalized_text,
    )
    quality = QualityValidation(
        completeness=_check_result(completeness_findings),
        groundedness=_check_result(groundedness_findings),
        procedure_integrity=_check_result(procedure_findings),
        image_placement=_check_result(image_findings),
        coverage_report=coverage_report,
        repair_attempt_count=repair_attempt_count,
        validation_passed=not any(
            finding.severity == IssueSeverity.ERROR
            for finding in [
                *completeness_findings,
                *groundedness_findings,
                *procedure_findings,
                *image_findings,
            ]
        ),
        summary=_validation_summary(
            completeness_findings
            + groundedness_findings
            + procedure_findings
            + image_findings
        ),
    )
    return quality, _review_flags_from_findings(
        candidate_id=package.candidate_id,
        findings=(
            completeness_findings
            + groundedness_findings
            + procedure_findings
            + image_findings
        ),
    )


def document_status_from_quality(quality: QualityValidation) -> L4DocumentStatus:
    """Calculate document readiness from validation results."""

    findings = [
        *quality.completeness.findings,
        *quality.groundedness.findings,
        *quality.procedure_integrity.findings,
        *quality.image_placement.findings,
    ]
    if any(finding.severity == IssueSeverity.ERROR for finding in findings):
        return L4DocumentStatus.BLOCKED
    if any(finding.severity == IssueSeverity.WARNING for finding in findings):
        return L4DocumentStatus.READY_WITH_WARNINGS
    return L4DocumentStatus.READY_FOR_DOCX


def should_repair_quality(quality: QualityValidation) -> bool:
    """Return whether validation findings should trigger targeted AI repair."""

    findings = [
        *quality.completeness.findings,
        *quality.groundedness.findings,
        *quality.procedure_integrity.findings,
        *quality.image_placement.findings,
    ]
    return any(
        finding.severity == IssueSeverity.ERROR and finding.repairable
        for finding in findings
    )


def _validate_completeness(
    *,
    ai_output: NormalizedL4AIOutput,
    package: CandidateGenerationPackage,
) -> tuple[list[CoverageItem], list[ValidationFinding]]:
    declared_status_by_id = {
        item.source_reference_id: item.status for item in ai_output.coverage_items
    }
    covered_ids = set(ai_output.covered_context_block_ids) | set(ai_output.covered_step_group_ids)
    covered_ids.update(image.image_id for image in ai_output.image_placements)
    covered_ids.update(table.table_id for table in package.planned_tables)
    coverage_report: list[CoverageItem] = []
    findings: list[ValidationFinding] = []
    for source_item in package.required_source_items:
        status = _coverage_status(
            source_item.item_id,
            declared_status_by_id.get(source_item.item_id),
            covered_ids,
        )
        coverage_report.append(
            CoverageItem(
                coverage_item_id=f"coverage-{source_item.item_id}",
                item_type=source_item.item_type,
                source_reference_id=source_item.item_id,
                required=source_item.required,
                status=status,
                generated_content_reference=_coverage_content_reference(
                    source_item.item_id,
                    status,
                ),
                explanation=f"{source_item.summary[:220]}",
                traceability=source_item.traceability,
            )
        )
        if source_item.required and status in {CoverageStatus.MISSING, CoverageStatus.UNCERTAIN}:
            findings.append(
                ValidationFinding(
                    finding_id=f"missing-{source_item.item_id}",
                    severity=IssueSeverity.ERROR,
                    code=NormalizedL4ReviewFlagCode.MISSING_REQUIRED_INFORMATION,
                    message=f"Required source item was not preserved: {source_item.summary[:180]}",
                    affected_section="l4_information",
                    source_evidence=source_item.traceability,
                    generated_content_reference=source_item.item_id,
                    repairable=True,
                )
            )
    return coverage_report, findings


def _validate_groundedness(
    *,
    ai_output: NormalizedL4AIOutput,
) -> list[ValidationFinding]:
    findings: list[ValidationFinding] = []
    for index, claim in enumerate(ai_output.generated_claims, start=1):
        has_source = any(
            [
                claim.source_traceability.source_pages,
                claim.source_traceability.source_unit_ids,
                claim.source_traceability.evidence_ids,
                claim.source_traceability.image_ids,
                claim.source_traceability.table_ids,
            ]
        )
        if not claim.supported or not has_source:
            findings.append(
                ValidationFinding(
                    finding_id=f"unsupported-claim-{index}",
                    severity=IssueSeverity.ERROR,
                    code=NormalizedL4ReviewFlagCode.UNSUPPORTED_GENERATED_CLAIM,
                    message=f"Generated claim lacks source support: {claim.claim_text[:180]}",
                    affected_section=claim.generated_content_reference,
                    source_evidence=claim.source_traceability,
                    generated_content_reference=claim.generated_content_reference,
                    repairable=True,
                )
            )
    return findings


def _validate_procedure_integrity(
    *,
    ai_output: NormalizedL4AIOutput,
    package: CandidateGenerationPackage,
    normalized_text: str,
) -> list[ValidationFinding]:
    findings: list[ValidationFinding] = []
    if not normalized_text.strip():
        findings.append(
            ValidationFinding(
                finding_id="empty-procedure",
                severity=IssueSeverity.ERROR,
                code=NormalizedL4ReviewFlagCode.INCOMPLETE_PROCEDURE,
                message="L4 instructional content is empty.",
                affected_section="l4_information.normalized_text",
                source_evidence=package.generation_plan.source_traceability,
                generated_content_reference="l4_information.normalized_text",
            )
        )
    expected_steps = {step.step_group_id for step in package.generation_plan.procedure_outline}
    covered_steps = set(ai_output.covered_step_group_ids)
    missing_steps = expected_steps - covered_steps
    if missing_steps:
        findings.append(
            ValidationFinding(
                finding_id="missing-procedure-steps",
                severity=IssueSeverity.ERROR,
                code=NormalizedL4ReviewFlagCode.INCOMPLETE_PROCEDURE,
                message=f"Procedure does not cover planned step groups: {sorted(missing_steps)}.",
                affected_section="l4_information.normalized_text",
                source_evidence=package.generation_plan.source_traceability,
                generated_content_reference="l4_information.normalized_text",
            )
        )
    primary = package.generation_plan.primary_t_code_or_app
    if primary is not None and primary.name.lower() not in normalized_text.lower():
        findings.append(
            ValidationFinding(
                finding_id="missing-primary-reference",
                severity=IssueSeverity.ERROR,
                code=NormalizedL4ReviewFlagCode.PRIMARY_PROCESS_DRIFT,
                message=(
                    "Procedure does not reference primary system or transaction "
                    f"{primary.name}."
                ),
                affected_section="l4_information.normalized_text",
                source_evidence=package.generation_plan.source_traceability,
                generated_content_reference="l4_information.normalized_text",
            )
        )
    if _contains_obvious_sibling_process(package.candidate_id, normalized_text):
        findings.append(
            ValidationFinding(
                finding_id="sibling-process-drift",
                severity=IssueSeverity.ERROR,
                code=NormalizedL4ReviewFlagCode.MULTIPLE_ACTIONS_DETECTED,
                message=(
                    "Procedure appears to include a sibling L4 action that should "
                    "remain separate."
                ),
                affected_section="l4_information.normalized_text",
                source_evidence=package.generation_plan.source_traceability,
                generated_content_reference="l4_information.normalized_text",
            )
        )
    return findings


def _validate_image_placement(
    *,
    ai_output: NormalizedL4AIOutput,
    package: CandidateGenerationPackage,
    normalized_text: str,
) -> list[ValidationFinding]:
    findings: list[ValidationFinding] = []
    planned_image_ids = {image.image_id for image in package.planned_images}
    required_l4_image_ids = {
        image.image_id
        for image in package.planned_images
        if is_l4_instructional_image(image)
    }
    placed_image_ids = {image.image_id for image in ai_output.image_placements}
    missing = required_l4_image_ids - placed_image_ids
    unknown = placed_image_ids - planned_image_ids
    misplaced_support_images = placed_image_ids - required_l4_image_ids - unknown
    for image_id in sorted(missing):
        findings.append(
            ValidationFinding(
                finding_id=f"missing-image-{image_id}",
                severity=IssueSeverity.ERROR,
                code=NormalizedL4ReviewFlagCode.MISSING_IMAGE,
                message=f"Planned image {image_id} was not placed in the normalized text.",
                affected_section="l4_information.normalized_text",
                source_evidence=SourceTraceability(image_ids=[image_id]),
                generated_content_reference=image_id,
            )
        )
    for image_id in sorted(misplaced_support_images):
        findings.append(
            ValidationFinding(
                finding_id=f"support-image-in-l4-{image_id}",
                severity=IssueSeverity.ERROR,
                code=NormalizedL4ReviewFlagCode.IMAGE_CONTEXT_MISMATCH,
                message=(
                    f"Support/reference image {image_id} was placed in "
                    "l4_information.normalized_text. Keep support visuals out of the "
                    "executable L4 body."
                ),
                affected_section="l4_information.normalized_text",
                source_evidence=SourceTraceability(image_ids=[image_id]),
                generated_content_reference=image_id,
                repairable=True,
            )
        )
    for image_id in sorted(unknown):
        findings.append(
            ValidationFinding(
                finding_id=f"unplanned-image-{image_id}",
                severity=IssueSeverity.ERROR,
                code=NormalizedL4ReviewFlagCode.IMAGE_CONTEXT_MISMATCH,
                message=f"Image {image_id} was placed but is not planned for this candidate.",
                affected_section="l4_information.normalized_text",
                source_evidence=SourceTraceability(image_ids=[image_id]),
                generated_content_reference=image_id,
            )
        )
    for image in ai_output.image_placements:
        if image.placeholder not in normalized_text:
            findings.append(
                ValidationFinding(
                    finding_id=f"placeholder-missing-{image.image_id}",
                    severity=IssueSeverity.ERROR,
                    code=NormalizedL4ReviewFlagCode.UNREGISTERED_IMAGE_PLACEHOLDER,
                    message=f"Placeholder {image.placeholder} for {image.image_id} is not in text.",
                    affected_section="l4_information.normalized_text",
                    source_evidence=image.source_traceability,
                    generated_content_reference=image.image_id,
                )
            )
        elif normalized_text.count(image.placeholder) != 1:
            findings.append(
                ValidationFinding(
                    finding_id=f"placeholder-duplicate-{image.image_id}",
                    severity=IssueSeverity.ERROR,
                    code=NormalizedL4ReviewFlagCode.UNREGISTERED_IMAGE_PLACEHOLDER,
                    message=f"Placeholder {image.placeholder} must appear exactly once.",
                    affected_section="l4_information.normalized_text",
                    source_evidence=image.source_traceability,
                    generated_content_reference=image.image_id,
                )
            )
    return findings


def _validate_l4_support_section_separation(
    *,
    package: CandidateGenerationPackage,
    normalized_text: str,
) -> list[ValidationFinding]:
    support_headings = [
        heading
        for heading in _markdown_subheadings(normalized_text)
        if _is_support_information_heading(heading)
    ]
    if not support_headings:
        return []
    return [
        ValidationFinding(
            finding_id="support-sections-inside-l4-body",
            severity=IssueSeverity.ERROR,
            code=NormalizedL4ReviewFlagCode.PROCEDURE_VALIDATION_FAILED,
            message=(
                "l4_information.normalized_text contains support-information heading(s) "
                f"that belong only under support_information: {support_headings}."
            ),
            affected_section="l4_information.normalized_text",
            source_evidence=package.generation_plan.source_traceability,
            generated_content_reference="l4_information.normalized_text",
            repairable=True,
        )
    ]


def _validate_user_facing_source_references(
    *,
    ai_output: NormalizedL4AIOutput,
    package: CandidateGenerationPackage,
) -> list[ValidationFinding]:
    fields = {
        "support_information.introduction_purpose": (
            ai_output.introduction_purpose.normalized_text
        ),
        "support_information.sub_process_general_concepts": (
            ai_output.sub_process_general_concepts.normalized_text
        ),
        "support_information.exceptions_and_troubleshooting": (
            ai_output.exceptions_and_troubleshooting.normalized_text
        ),
        "support_information.appendix": ai_output.appendix.normalized_text,
        "l4_information.normalized_text": ai_output.l4_normalized_text,
    }
    findings: list[ValidationFinding] = []
    for field_name, text in fields.items():
        matches = _source_reference_matches(text)
        if matches:
            findings.append(
                ValidationFinding(
                    finding_id=f"source-reference-language-{field_name.replace('.', '-')}",
                    severity=IssueSeverity.ERROR,
                    code=NormalizedL4ReviewFlagCode.PROCEDURE_VALIDATION_FAILED,
                    message=(
                        f"{field_name} contains source-document or evidence-reference "
                        f"language that must not appear in the standalone guide: {matches}. "
                        "Rewrite as direct guide prose while preserving only supported facts."
                    ),
                    affected_section=field_name,
                    source_evidence=package.generation_plan.source_traceability,
                    generated_content_reference=field_name,
                    repairable=True,
                )
            )
    return findings


def _validate_reference_guide_mode(
    *,
    package: CandidateGenerationPackage,
) -> list[ValidationFinding]:
    if not is_reference_guide_package(package):
        return []
    return [
        ValidationFinding(
            finding_id="training-reference-guide-review",
            severity=IssueSeverity.WARNING,
            code=NormalizedL4ReviewFlagCode.HUMAN_REVIEW_REQUIRED,
            message=(
                "Training-reference guide was generated from review-required source context. "
                "Review before DOCX publication."
            ),
            affected_section="l4_information.normalized_text",
            source_evidence=package.generation_plan.source_traceability,
            generated_content_reference="l4_information.normalized_text",
            repairable=False,
        )
    ]


def _source_reference_matches(text: str) -> list[str]:
    matches: list[str] = []
    for pattern in SOURCE_REFERENCE_PATTERNS:
        for match in pattern.finditer(text):
            phrase = re.sub(r"\s+", " ", match.group(0)).strip()
            if phrase not in matches:
                matches.append(phrase)
    return matches[:8]


def _markdown_subheadings(normalized_text: str) -> list[str]:
    return [
        _normalize_heading(match.group("title"))
        for match in MARKDOWN_SUBHEADING_PATTERN.finditer(normalized_text)
    ]


def _normalize_heading(value: str) -> str:
    value = re.sub(r"[*_`]+", "", value)
    value = value.strip().strip("#:").lower()
    return re.sub(r"\s+", " ", value)


def _is_support_information_heading(heading: str) -> bool:
    for blocked in SUPPORT_SECTION_HEADINGS:
        if heading == blocked:
            return True
        if heading.startswith(f"{blocked} "):
            return True
        if heading.startswith(f"{blocked} /"):
            return True
        if heading.startswith(f"{blocked}:"):
            return True
    return False


def _coverage_status(
    item_id: str,
    declared_status: str | None,
    covered_ids: set[str],
) -> CoverageStatus:
    if declared_status:
        try:
            return CoverageStatus(declared_status)
        except ValueError:
            pass
    return CoverageStatus.REWRITTEN if item_id in covered_ids else CoverageStatus.MISSING


def _coverage_content_reference(
    item_id: str,
    status: CoverageStatus,
) -> str | None:
    if status in {CoverageStatus.MISSING, CoverageStatus.UNCERTAIN}:
        return None
    return item_id


def _check_result(findings: list[ValidationFinding]) -> ValidationCheckResult:
    if any(finding.severity == IssueSeverity.ERROR for finding in findings):
        status = ValidationCheckStatus.FAILED
    elif findings:
        status = ValidationCheckStatus.WARNING
    else:
        status = ValidationCheckStatus.PASSED
    return ValidationCheckResult(status=status, findings=findings)


def _review_flags_from_findings(
    *,
    candidate_id: str,
    findings: list[ValidationFinding],
) -> list[NormalizedL4ReviewFlag]:
    return [
        NormalizedL4ReviewFlag(
            code=finding.code,
            severity=finding.severity,
            message=finding.message,
            candidate_id=candidate_id,
            affected_section=finding.affected_section,
            source_evidence=finding.source_evidence,
            generated_content_reference=finding.generated_content_reference,
            recommended_action=(
                "Repair the generated L4 content using only the referenced source evidence."
            ),
        )
        for finding in findings
    ]


def _validation_summary(findings: list[ValidationFinding]) -> str:
    error_count = sum(1 for finding in findings if finding.severity == IssueSeverity.ERROR)
    warning_count = sum(1 for finding in findings if finding.severity == IssueSeverity.WARNING)
    if not findings:
        return "All normalized L4 quality checks passed."
    return f"Quality checks found {error_count} error(s) and {warning_count} warning(s)."


def _contains_obvious_sibling_process(candidate_id: str, normalized_text: str) -> bool:
    sentences = _validation_sentences(normalized_text)
    if candidate_id == "clearing-automatic-f13":
        return _contains_unscoped_sibling_reference(
            sentences,
            patterns=(
                r"\bfb02\b",
                r"\bf-?03\b",
                r"\bcharge\s+off\b",
                r"\bwrite\s+off\b",
            ),
        )
    if candidate_id == "clearing-assignment-correction-fb02":
        return _contains_unscoped_sibling_reference(
            sentences,
            patterns=(
                r"\brun\s+automatic\s+clearing\b",
                r"\bf\.?13\b",
            ),
        )
    if candidate_id == "clearing-manual-gl-f03":
        return _contains_unscoped_sibling_reference(
            sentences,
            patterns=(
                r"\brun\s+automatic\s+clearing\s+with\s+f\.?13\b",
                r"\bcorrect\s+assignment\s+fields\s+with\s+fb02\b",
            ),
        )
    if candidate_id == "clearing-charge-off-write-off-difference":
        return _contains_unscoped_sibling_reference(
            sentences,
            patterns=(
                r"\bcorrect\s+assignment\s+fields\s+with\s+fb02\b",
                r"\brun\s+automatic\s+clearing\s+with\s+f\.?13\b",
            ),
        )
    return False


def _contains_unscoped_sibling_reference(
    sentences: list[str],
    *,
    patterns: tuple[str, ...],
) -> bool:
    compiled = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    for sentence in sentences:
        if any(pattern.search(sentence) for pattern in compiled) and not (
            _is_explicit_boundary_reference(sentence)
        ):
            return True
    return False


def _is_explicit_boundary_reference(sentence: str) -> bool:
    normalized = re.sub(r"\s+", " ", sentence.lower()).strip()
    boundary_phrases = (
        "separate clearing activity",
        "separate activity",
        "separate procedure",
        "separate l4",
        "rather than this",
        "not part of this",
        "outside this procedure",
        "outside the procedure",
        "once assignments match",
    )
    return any(phrase in normalized for phrase in boundary_phrases)


def _validation_sentences(normalized_text: str) -> list[str]:
    rough_sentences = re.split(r"(?<=[.!?])\s+|\n+", normalized_text)
    return [sentence.strip() for sentence in rough_sentences if sentence.strip()]


def _validate_diagnostics_consistency(
    plan_result: SupportContextAndL4PlanResult,
    diagnostics: Mapping[str, Any],
    errors: list[str],
) -> None:
    if _diagnostics_str(diagnostics, "schema_version") != plan_result.schema_version:
        errors.append("diagnostics schema_version must match generation plan schema_version.")
    if _diagnostics_str(diagnostics, "document_id") != plan_result.document_id:
        errors.append("diagnostics document_id must match generation plan.")
    if _diagnostics_str(diagnostics, "source_file_name") != plan_result.source_file_name:
        errors.append("diagnostics source_file_name must match generation plan.")
    if _diagnostics_str(diagnostics, "module_version") != (
        "support_context_and_l4_generation_plan.v1"
    ):
        errors.append(
            "diagnostics module_version must be support_context_and_l4_generation_plan.v1."
        )


def _validate_payload_consistency(
    plan_result: SupportContextAndL4PlanResult,
    payload: Mapping[str, Any],
    errors: list[str],
) -> None:
    payload_document_id = _payload_str(payload, "document_id")
    if payload_document_id and payload_document_id != plan_result.document_id:
        errors.append("payload document_id does not match generation plan.")
    payload_source_name = _payload_str(payload, "source_file_name")
    if payload_source_name and payload_source_name != plan_result.source_file_name:
        errors.append("payload source_file_name does not match generation plan.")
    payload_page_count = _payload_int(payload, "page_count")
    if payload_page_count and payload_page_count != plan_result.metadata.page_count:
        errors.append("payload page_count does not match generation plan.")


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


def _diagnostics_str(diagnostics: Mapping[str, Any], key: str) -> str | None:
    value = diagnostics.get(key)
    return value if isinstance(value, str) and value else None
