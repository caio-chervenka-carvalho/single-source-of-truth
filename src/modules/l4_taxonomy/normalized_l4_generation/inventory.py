"""Deterministic input inventory for normalized L4 generation."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..contracts.l4_candidate_detection import (
    ConfidenceLabel,
    ConfidenceScore,
    IssueSeverity,
    SourceFileType,
)
from ..contracts.normalized_l4_generation import NormalizedL4ReviewFlag, NormalizedL4ReviewFlagCode
from ..contracts.support_context_and_l4_generation_plan import (
    CandidateSupportContext,
    ContextBlockRequirement,
    L4GenerationPlan,
    PlannedImage,
    PlannedTable,
    PlanStatus,
    SourceTraceability,
    SupportContextAndL4PlanResult,
    SupportContextBlock,
)

PAGE_MARKER_PATTERN = re.compile(r"^--- PAGE (?P<page>\d+) ---\s*$", re.MULTILINE)
IMAGE_BLOCK_PATTERN = re.compile(
    r"\[IMAGE BLOCK\](?P<body>.*?)(?=\n\s*\[IMAGE BLOCK\]|\n--- PAGE |\Z)",
    re.DOTALL,
)
IMAGE_DESCRIPTION_PATTERN = re.compile(
    r"Image description:\s*(?P<description>.*?)(?:\nImage hints:|\Z)",
    re.DOTALL,
)
TRAINING_REFERENCE_ROLE = "training_reference"


class NormalizedL4InventoryModel(BaseModel):
    """Base model for deterministic inventory records."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")


class SourcePage(NormalizedL4InventoryModel):
    """One page of source text."""

    page_number: int = Field(ge=1)
    source_unit_id: str
    text: str


class ImageInventoryItem(NormalizedL4InventoryModel):
    """Image metadata combined from payload and source image blocks."""

    image_id: str
    placeholder: str
    source_page: int = Field(ge=1)
    path: str
    visual_description: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RequiredSourceItem(NormalizedL4InventoryModel):
    """One required item that must be represented in generated output."""

    item_id: str
    item_type: str
    summary: str
    required: bool
    traceability: SourceTraceability


class CandidateGenerationPackage(NormalizedL4InventoryModel):
    """All source-grounded inputs for generating one candidate L4."""

    document_id: str
    source_file_name: str
    document_role: str
    source_file_type: SourceFileType
    page_count: int
    processed_text_path: str | None = None
    processed_images_dir: str | None = None
    source_schema_version: str | None = None
    input_fingerprint: str
    candidate_context: CandidateSupportContext
    generation_plan: L4GenerationPlan
    context_blocks: list[SupportContextBlock]
    context_blocks_by_id: dict[str, SupportContextBlock]
    source_pages: list[SourcePage]
    planned_images: list[PlannedImage]
    planned_tables: list[PlannedTable]
    image_inventory: dict[str, ImageInventoryItem]
    required_source_items: list[RequiredSourceItem]

    @property
    def candidate_id(self) -> str:
        """Return the candidate identifier."""

        return self.generation_plan.candidate_id

    @property
    def plan_id(self) -> str:
        """Return the generation plan identifier."""

        return self.generation_plan.plan_id


class GenerationInventory(NormalizedL4InventoryModel):
    """Document-level inventory for normalized L4 generation."""

    plan_result: SupportContextAndL4PlanResult
    diagnostics: dict[str, Any]
    input_fingerprint: str
    source_pages: list[SourcePage]
    image_inventory: dict[str, ImageInventoryItem]
    eligible_packages: list[CandidateGenerationPackage]
    blocked_candidates: list[tuple[str, str, list[NormalizedL4ReviewFlag]]] = Field(
        default_factory=list
    )
    skipped_candidates: list[tuple[str, str, list[NormalizedL4ReviewFlag]]] = Field(
        default_factory=list
    )


def is_l4_instructional_image(image: PlannedImage) -> bool:
    """Return whether a planned image belongs in the executable L4 body."""

    return image.target_step_group_id is not None


def is_reference_guide_package(package: CandidateGenerationPackage) -> bool:
    """Return whether this package should produce a review-ready reference guide."""

    return (
        package.document_role == TRAINING_REFERENCE_ROLE
        and package.generation_plan.plan_status == PlanStatus.INSUFFICIENT_SOURCE
    )


def build_generation_inventory(
    *,
    plan_result: SupportContextAndL4PlanResult,
    diagnostics: Mapping[str, Any],
    document_text: str,
    payload: Mapping[str, Any],
) -> GenerationInventory:
    """Build deterministic candidate packages from the upstream plan artifact."""

    source_pages = _extract_pages(document_text, plan_result.metadata.page_count)
    image_inventory = _build_image_inventory(payload=payload, source_pages=source_pages)
    input_fingerprint = _input_fingerprint(
        plan_artifact=plan_result.model_dump(mode="json"),
        document_text=document_text,
        payload=payload,
    )
    contexts_by_id = {context.candidate_id: context for context in plan_result.candidate_contexts}
    source_pages_by_number = {page.page_number: page for page in source_pages}
    packages: list[CandidateGenerationPackage] = []
    blocked: list[tuple[str, str, list[NormalizedL4ReviewFlag]]] = []
    skipped: list[tuple[str, str, list[NormalizedL4ReviewFlag]]] = []

    plan_candidate_ids = {plan.candidate_id for plan in plan_result.generation_plans}
    for context in plan_result.candidate_contexts:
        if context.candidate_id not in plan_candidate_ids:
            skipped.append(
                (
                    context.candidate_id,
                    (
                        f"Candidate plan status is {context.plan_status.value}; "
                        "no normalized L4 generated."
                    ),
                    _flags_for_blocked_context(context),
                )
            )

    for plan in plan_result.generation_plans:
        context = contexts_by_id.get(plan.candidate_id)
        if context is None:
            blocked.append(
                (
                    plan.candidate_id,
                    "Generation plan references a missing candidate context.",
                    [
                        _review_flag(
                            code=NormalizedL4ReviewFlagCode.MISSING_REQUIRED_INFORMATION,
                            severity=IssueSeverity.ERROR,
                            candidate_id=plan.candidate_id,
                            message=(
                                "Generation plan cannot be used because candidate "
                                "context is missing."
                            ),
                        )
                    ],
                )
            )
            continue
        if not _plan_is_eligible(
            plan=plan,
            context=context,
            document_role=plan_result.document_role.primary_role.value,
        ):
            skipped_candidates = (
                skipped
                if _plan_should_be_skipped(plan)
                else blocked
            )
            skipped_candidates.append(
                (
                    plan.candidate_id,
                    (
                        f"Generation plan status is {plan.plan_status.value}; "
                        "no normalized L4 generated."
                    ),
                    _flags_for_ineligible_plan(plan),
                )
            )
            continue
        page_numbers = sorted(set(plan.source_traceability.source_pages))
        package_pages = [
            source_pages_by_number[page]
            for page in page_numbers
            if page in source_pages_by_number
        ]
        context_blocks_by_id = {
            block.context_block_id: block for block in context.context_blocks
        }
        packages.append(
            CandidateGenerationPackage(
                document_id=plan_result.document_id,
                source_file_name=plan_result.source_file_name,
                document_role=plan_result.document_role.primary_role.value,
                source_file_type=plan_result.metadata.source_file_type,
                page_count=plan_result.metadata.page_count,
                processed_text_path=plan_result.metadata.processed_text_path,
                processed_images_dir=plan_result.metadata.processed_images_dir,
                source_schema_version=plan_result.metadata.source_schema_version,
                input_fingerprint=input_fingerprint,
                candidate_context=context,
                generation_plan=plan,
                context_blocks=context.context_blocks,
                context_blocks_by_id=context_blocks_by_id,
                source_pages=package_pages,
                planned_images=[image for image in plan.images_to_include if image.include],
                planned_tables=[table for table in plan.tables_to_include if table.include],
                image_inventory=image_inventory,
                required_source_items=_required_source_items(plan=plan, context=context),
            )
        )

    return GenerationInventory(
        plan_result=plan_result,
        diagnostics=dict(diagnostics),
        input_fingerprint=input_fingerprint,
        source_pages=source_pages,
        image_inventory=image_inventory,
        eligible_packages=packages,
        blocked_candidates=blocked,
        skipped_candidates=skipped,
    )


def _plan_is_eligible(
    *,
    plan: L4GenerationPlan,
    context: CandidateSupportContext,
    document_role: str,
) -> bool:
    if plan.plan_status == PlanStatus.READY_FOR_GENERATION:
        return True
    if plan.plan_status != PlanStatus.PARTIAL:
        return _is_training_reference_guide_eligible(
            plan=plan,
            context=context,
            document_role=document_role,
        )
    return not any(item.blocks_ready_generation for item in plan.missing_information)


def _plan_should_be_skipped(plan: L4GenerationPlan) -> bool:
    return plan.plan_status in {PlanStatus.NO_PLAN, PlanStatus.INSUFFICIENT_SOURCE}


def _is_training_reference_guide_eligible(
    *,
    plan: L4GenerationPlan,
    context: CandidateSupportContext,
    document_role: str,
) -> bool:
    return (
        document_role == TRAINING_REFERENCE_ROLE
        and plan.plan_status == PlanStatus.INSUFFICIENT_SOURCE
        and bool(context.context_blocks)
        and bool(plan.section_sequence)
    )


def _required_source_items(
    *,
    plan: L4GenerationPlan,
    context: CandidateSupportContext,
) -> list[RequiredSourceItem]:
    items: list[RequiredSourceItem] = []
    for block in context.context_blocks:
        if block.requirement in {
            ContextBlockRequirement.REQUIRED,
            ContextBlockRequirement.REVIEW_REQUIRED,
        }:
            items.append(
                RequiredSourceItem(
                    item_id=block.context_block_id,
                    item_type=f"context:{block.context_type.value}",
                    summary=block.content_summary,
                    required=block.requirement == ContextBlockRequirement.REQUIRED,
                    traceability=block.traceability,
                )
            )
    for step in plan.procedure_outline:
        items.append(
            RequiredSourceItem(
                item_id=step.step_group_id,
                item_type="procedure_step_group",
                summary=f"{step.objective} {step.instruction_intent}".strip(),
                required=True,
                traceability=step.source_traceability,
            )
        )
    for image in plan.images_to_include:
        if image.include:
            is_l4_image = is_l4_instructional_image(image)
            items.append(
                RequiredSourceItem(
                    item_id=image.image_id,
                    item_type="image",
                    summary=image.instructional_purpose,
                    required=is_l4_image,
                    traceability=SourceTraceability(
                        source_pages=[image.source_page],
                        image_ids=[image.image_id],
                        image_placeholders=(
                            [image.image_placeholder] if image.image_placeholder else []
                        ),
                    ),
                )
            )
    for table in plan.tables_to_include:
        if table.include:
            items.append(
                RequiredSourceItem(
                    item_id=table.table_id,
                    item_type="table",
                    summary=_table_summary(table=table, context=context),
                    required=True,
                    traceability=_table_traceability(table=table, context=context),
                )
            )
    return items


def _table_summary(
    *,
    table: PlannedTable,
    context: CandidateSupportContext,
) -> str:
    related_blocks = _table_context_blocks(table=table, context=context)
    if not related_blocks:
        return table.instructional_purpose
    return " ".join(block.content_summary for block in related_blocks[:8])


def _table_traceability(
    *,
    table: PlannedTable,
    context: CandidateSupportContext,
) -> SourceTraceability:
    related_blocks = _table_context_blocks(table=table, context=context)
    if not related_blocks:
        return SourceTraceability(
            source_pages=[table.source_page],
            table_ids=[table.table_id],
        )
    merged = _merge_many_traceability([block.traceability for block in related_blocks])
    return SourceTraceability(
        source_pages=sorted(set(merged.source_pages)),
        source_unit_ids=sorted(set(merged.source_unit_ids)),
        text_span_ids=sorted(set(merged.text_span_ids)),
        evidence_ids=sorted(set(merged.evidence_ids)),
        boundary_range_ids=sorted(set(merged.boundary_range_ids)),
        image_ids=sorted(set(merged.image_ids)),
        image_placeholders=sorted(set(merged.image_placeholders)),
        table_ids=sorted({*merged.table_ids, table.table_id}),
    )


def _table_context_blocks(
    *,
    table: PlannedTable,
    context: CandidateSupportContext,
) -> list[SupportContextBlock]:
    blocks = [
        block
        for block in sorted(context.context_blocks, key=_context_sort_key)
        if table.table_id in block.traceability.table_ids
    ]
    required_blocks = [
        block
        for block in blocks
        if block.requirement
        in {ContextBlockRequirement.REQUIRED, ContextBlockRequirement.REVIEW_REQUIRED}
    ]
    return required_blocks or blocks


def _context_sort_key(block: SupportContextBlock) -> tuple[int, int, str]:
    page_number = block.traceability.source_pages[0] if block.traceability.source_pages else 999_999
    ordering_hint = block.ordering_hint if block.ordering_hint is not None else 999_999
    return (page_number, ordering_hint, block.context_block_id)


def _merge_many_traceability(traces: list[SourceTraceability]) -> SourceTraceability:
    merged = SourceTraceability()
    for trace in traces:
        merged = SourceTraceability(
            source_pages=sorted(set(merged.source_pages + trace.source_pages)),
            source_unit_ids=sorted(set(merged.source_unit_ids + trace.source_unit_ids)),
            text_span_ids=sorted(set(merged.text_span_ids + trace.text_span_ids)),
            evidence_ids=sorted(set(merged.evidence_ids + trace.evidence_ids)),
            boundary_range_ids=sorted(
                set(merged.boundary_range_ids + trace.boundary_range_ids)
            ),
            image_ids=sorted(set(merged.image_ids + trace.image_ids)),
            image_placeholders=sorted(
                set(merged.image_placeholders + trace.image_placeholders)
            ),
            table_ids=sorted(set(merged.table_ids + trace.table_ids)),
        )
    return merged


def _extract_pages(document_text: str, page_count: int) -> list[SourcePage]:
    lines = document_text.splitlines()
    pages_by_number: dict[int, list[str]] = defaultdict(list)
    current_page = 1
    for line in lines:
        marker = PAGE_MARKER_PATTERN.match(line.strip())
        if marker:
            current_page = int(marker.group("page"))
            continue
        pages_by_number[current_page].append(line)
    return [
        SourcePage(
            page_number=page,
            source_unit_id=f"page-{page}",
            text="\n".join(pages_by_number.get(page, [])),
        )
        for page in range(1, page_count + 1)
    ]


def _build_image_inventory(
    *,
    payload: Mapping[str, Any],
    source_pages: list[SourcePage],
) -> dict[str, ImageInventoryItem]:
    descriptions_by_page = {
        page.page_number: _image_descriptions_for_page(page.text) for page in source_pages
    }
    image_order_by_page: dict[int, int] = defaultdict(int)
    inventory: dict[str, ImageInventoryItem] = {}
    for raw in payload.get("images", []):
        if not isinstance(raw, Mapping):
            continue
        image_id = str(raw.get("image_id") or "").strip()
        if not image_id:
            continue
        page_number = _positive_int(raw.get("page_number")) or 1
        image_order_by_page[page_number] += 1
        description_index = image_order_by_page[page_number] - 1
        page_descriptions = descriptions_by_page.get(page_number, [])
        visual_description = _optional_str(raw.get("visual_description"))
        if not visual_description and description_index < len(page_descriptions):
            visual_description = page_descriptions[description_index]
        placeholder = _optional_str(raw.get("placeholder")) or f"{{{{{image_id}}}}}"
        path = _optional_str(raw.get("saved_path")) or str(Path(image_id))
        inventory[image_id] = ImageInventoryItem(
            image_id=image_id,
            placeholder=placeholder,
            source_page=page_number,
            path=path,
            visual_description=visual_description,
            metadata={
                "sha256": raw.get("sha256"),
                "width": raw.get("width"),
                "height": raw.get("height"),
                "extension": raw.get("extension"),
                "ocr_text": raw.get("ocr_text"),
            },
        )
    return inventory


def _image_descriptions_for_page(page_text: str) -> list[str]:
    descriptions: list[str] = []
    for match in IMAGE_BLOCK_PATTERN.finditer(page_text):
        body = match.group("body")
        description_match = IMAGE_DESCRIPTION_PATTERN.search(body)
        if description_match:
            descriptions.append(_compact(description_match.group("description"), limit=900))
        else:
            descriptions.append(_compact(body, limit=900))
    return descriptions


def _flags_for_blocked_context(
    context: CandidateSupportContext,
) -> list[NormalizedL4ReviewFlag]:
    flags = [
        _review_flag(
            code=NormalizedL4ReviewFlagCode.HUMAN_REVIEW_REQUIRED,
            severity=IssueSeverity.WARNING,
            candidate_id=context.candidate_id,
            message=(
                "Candidate is not eligible for normalized L4 generation: "
                f"{context.plan_status.value}."
            ),
        )
    ]
    for missing in context.missing_information:
        flags.append(
            _review_flag(
                code=NormalizedL4ReviewFlagCode.MISSING_REQUIRED_INFORMATION,
                severity=missing.severity,
                candidate_id=context.candidate_id,
                message=missing.description,
                source_evidence=SourceTraceability(source_pages=missing.source_pages),
            )
        )
    return flags


def _flags_for_ineligible_plan(plan: L4GenerationPlan) -> list[NormalizedL4ReviewFlag]:
    flags = [
        _review_flag(
            code=NormalizedL4ReviewFlagCode.HUMAN_REVIEW_REQUIRED,
            severity=IssueSeverity.WARNING,
            candidate_id=plan.candidate_id,
            message=f"Generation plan is not eligible: {plan.plan_status.value}.",
            source_evidence=plan.source_traceability,
        )
    ]
    for missing in plan.missing_information:
        flags.append(
            _review_flag(
                code=NormalizedL4ReviewFlagCode.MISSING_REQUIRED_INFORMATION,
                severity=missing.severity,
                candidate_id=plan.candidate_id,
                message=missing.description,
                source_evidence=SourceTraceability(source_pages=missing.source_pages),
            )
        )
    return flags


def _review_flag(
    *,
    code: NormalizedL4ReviewFlagCode,
    severity: IssueSeverity,
    candidate_id: str,
    message: str,
    source_evidence: SourceTraceability | None = None,
) -> NormalizedL4ReviewFlag:
    return NormalizedL4ReviewFlag(
        code=code,
        severity=severity,
        message=message,
        candidate_id=candidate_id,
        source_evidence=source_evidence,
        recommended_action="Review upstream plan and source evidence before generating this L4.",
    )


def _input_fingerprint(
    *,
    plan_artifact: Mapping[str, Any],
    document_text: str,
    payload: Mapping[str, Any],
) -> str:
    fingerprint_payload = {
        "plan_artifact": plan_artifact,
        "document_text_sha256": hashlib.sha256(document_text.encode("utf-8")).hexdigest(),
        "payload": payload,
    }
    return hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _confidence(score: float | None, label: ConfidenceLabel, rationale: str) -> ConfidenceScore:
    return ConfidenceScore(score=score, label=label, rationale=rationale)


def _positive_int(value: Any) -> int | None:
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and value.isdigit():
        parsed = int(value)
        return parsed if parsed > 0 else None
    return None


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _compact(value: str, *, limit: int) -> str:
    compacted = re.sub(r"\s+", " ", value).strip()
    if len(compacted) <= limit:
        return compacted
    return compacted[: limit - 3].rstrip() + "..."
