"""Service for normalized L4 generation, traceability mapping, and validation."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from configuration.settings import Settings

from ..contracts.l4_candidate_detection import IssueSeverity
from ..contracts.normalized_l4_generation import (
    BlockedCandidateManifestEntry,
    GenerationStatus,
    ImageRegistryItem,
    L4InstructionalInformation,
    NormalizedL4Document,
    NormalizedL4GenerationManifest,
    NormalizedL4Metadata,
    NormalizedL4ReviewFlag,
    NormalizedL4ReviewFlagCode,
    NormalizedL4Traceability,
    NormalizedTextBlock,
    SkippedCandidateManifestEntry,
    SupportInformation,
    TableRegistryItem,
    TraceabilityReference,
)
from ..contracts.support_context_and_l4_generation_plan import (
    ContextBlockRequirement,
    SourceTraceability,
)
from .ai_models import NormalizedL4AIOutput
from .artifacts import write_manifest_and_diagnostics, write_normalized_l4_document
from .inventory import (
    CandidateGenerationPackage,
    GenerationInventory,
    ImageInventoryItem,
    build_generation_inventory,
)
from .prompts import SYSTEM_PROMPT, build_human_prompt
from .state import NormalizedL4GraphState
from .validators import (
    build_quality_validation,
    document_status_from_quality,
    should_repair_quality,
    validate_generated_document,
    validate_normalized_l4_generation_inputs,
)

logger = logging.getLogger(__name__)
PROVIDER_ERROR_MESSAGE_LIMIT = 900
NON_RETRYABLE_PROVIDER_ERROR_CODES = {
    "billing_hard_limit_reached",
    "insufficient_quota",
    "invalid_api_key",
    "model_not_found",
}
NON_RETRYABLE_PROVIDER_STATUS_CODES = {400, 401, 403}
SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9_\-.]+", re.IGNORECASE),
)


class NormalizedL4Generator(Protocol):
    """Structured AI generator interface for normalized L4 content."""

    model_name: str

    def generate(
        self,
        *,
        package: CandidateGenerationPackage,
        previous_error: str | None = None,
        validation_findings: list[str] | None = None,
        existing_output: dict[str, Any] | None = None,
    ) -> NormalizedL4AIOutput:
        """Return one strict normalized L4 AI output."""


class LangChainNormalizedL4Generator:
    """LangChain OpenAI structured-output normalized L4 generator."""

    def __init__(
        self,
        *,
        model_name: str,
        api_key: str | None = None,
        timeout_seconds: float | None = None,
        provider_max_retries: int = 0,
    ) -> None:
        """Create a structured OpenAI generator without logging secrets."""

        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {"model": model_name, "temperature": 0}
        if api_key:
            kwargs["api_key"] = api_key
        if timeout_seconds is not None:
            kwargs["timeout"] = timeout_seconds
        kwargs["max_retries"] = provider_max_retries
        llm = ChatOpenAI(**kwargs)
        self._structured_llm = llm.with_structured_output(NormalizedL4AIOutput)
        self.model_name = model_name

    def generate(
        self,
        *,
        package: CandidateGenerationPackage,
        previous_error: str | None = None,
        validation_findings: list[str] | None = None,
        existing_output: dict[str, Any] | None = None,
    ) -> NormalizedL4AIOutput:
        """Invoke OpenAI through LangChain and validate structured output."""

        messages = [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                build_human_prompt(
                    package=package,
                    previous_error=previous_error,
                    validation_findings=validation_findings,
                    existing_output=existing_output,
                ),
            ),
        ]
        response = self._structured_llm.invoke(messages)
        if isinstance(response, NormalizedL4AIOutput):
            return response
        return NormalizedL4AIOutput.model_validate(response)


class NormalizedL4GenerationService:
    """Generate independent normalized L4 JSON documents from approved plans."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        generator: NormalizedL4Generator | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.generator = generator or self._build_default_generator()
        self._graph = self._build_graph()

    def generate(
        self,
        *,
        generation_plan_artifact: Mapping[str, Any],
        generation_diagnostics_artifact: Mapping[str, Any],
        document_text: str,
        payload: Mapping[str, Any],
        output_dir: str | Path,
    ) -> NormalizedL4GenerationManifest:
        """Generate and persist normalized L4 documents for one source document."""

        logger.info("Starting normalized L4 generation.")
        state = self._graph.invoke(
            {
                "generation_plan_artifact": generation_plan_artifact,
                "generation_diagnostics_artifact": generation_diagnostics_artifact,
                "document_text": document_text,
                "payload": payload,
                "output_dir": str(output_dir),
            }
        )
        manifest = state["final_manifest"]
        logger.info(
            "Completed normalized L4 generation.",
            extra={
                "document_id": manifest.document_id,
                "generated_l4_count": manifest.generated_l4_count,
                "generation_status": manifest.generation_status.value,
            },
        )
        return manifest

    def _build_default_generator(self) -> NormalizedL4Generator | None:
        if not getattr(self.settings, "enable_ai_normalized_l4_generation", True):
            return None
        api_key = getattr(self.settings, "openai_api_key", None)
        if api_key is None:
            return None
        return LangChainNormalizedL4Generator(
            model_name=getattr(self.settings, "openai_model", "gpt-4.1-mini"),
            api_key=api_key.get_secret_value(),
            timeout_seconds=(
                getattr(
                    self.settings,
                    "normalized_l4_generation_openai_timeout_seconds",
                    None,
                )
                or getattr(self.settings, "openai_timeout_seconds", 60.0)
            ),
            provider_max_retries=getattr(self.settings, "openai_provider_max_retries", 0),
        )

    def _build_graph(self):
        from langgraph.graph import END, StateGraph

        graph = StateGraph(NormalizedL4GraphState)
        graph.add_node("validate_inputs", self._validate_inputs_node)
        graph.add_node("build_inventory", self._build_inventory_node)
        graph.add_node("process_candidates", self._process_candidates_node)
        graph.add_node("finalize", self._finalize_node)

        graph.set_entry_point("validate_inputs")
        graph.add_edge("validate_inputs", "build_inventory")
        graph.add_edge("build_inventory", "process_candidates")
        graph.add_edge("process_candidates", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile()

    def _validate_inputs_node(
        self,
        state: NormalizedL4GraphState,
    ) -> NormalizedL4GraphState:
        parsed = validate_normalized_l4_generation_inputs(
            generation_plan_artifact=state["generation_plan_artifact"],
            generation_diagnostics_artifact=state["generation_diagnostics_artifact"],
            document_text=state["document_text"],
            payload=state["payload"],
        )
        return {**state, "parsed_inputs": parsed}

    def _build_inventory_node(
        self,
        state: NormalizedL4GraphState,
    ) -> NormalizedL4GraphState:
        inventory = build_generation_inventory(
            plan_result=state["parsed_inputs"].plan_result,
            diagnostics=state["parsed_inputs"].diagnostics,
            document_text=state["document_text"],
            payload=state["payload"],
        )
        return {**state, "inventory": inventory}

    def _process_candidates_node(
        self,
        state: NormalizedL4GraphState,
    ) -> NormalizedL4GraphState:
        output_dir = Path(state["output_dir"])
        inventory: GenerationInventory = state["inventory"]
        generated_entries = []
        blocked_entries = [
            BlockedCandidateManifestEntry(
                candidate_id=candidate_id,
                reason=reason,
                review_flags=flags,
            )
            for candidate_id, reason, flags in inventory.blocked_candidates
        ]
        skipped_entries = [
            SkippedCandidateManifestEntry(
                candidate_id=candidate_id,
                reason=reason,
                review_flags=flags,
            )
            for candidate_id, reason, flags in inventory.skipped_candidates
        ]
        candidate_diagnostics: list[dict[str, Any]] = []
        review_flags: list[NormalizedL4ReviewFlag] = []
        for _candidate_id, _reason, flags in inventory.blocked_candidates:
            review_flags.extend(flags)

        for package in inventory.eligible_packages:
            outcome = self._process_candidate(package)
            candidate_diagnostics.append(outcome["diagnostics"])
            if outcome.get("document") is not None:
                _path, entry = write_normalized_l4_document(
                    document=outcome["document"],
                    output_dir=output_dir,
                )
                generated_entries.append(entry)
                review_flags.extend(outcome["document"].review_flags)
            else:
                blocked_entries.append(
                    BlockedCandidateManifestEntry(
                        candidate_id=package.candidate_id,
                        generation_plan_id=package.plan_id,
                        reason=outcome["blocked_reason"],
                        review_flags=outcome["review_flags"],
                    )
                )
                review_flags.extend(outcome["review_flags"])

        return {
            **state,
            "generated_entries": generated_entries,
            "blocked_entries": blocked_entries,
            "skipped_entries": skipped_entries,
            "run_review_flags": review_flags,
            "candidate_diagnostics": candidate_diagnostics,
        }

    def _finalize_node(
        self,
        state: NormalizedL4GraphState,
    ) -> NormalizedL4GraphState:
        inventory: GenerationInventory = state["inventory"]
        generated_entries = state.get("generated_entries", [])
        blocked_entries = state.get("blocked_entries", [])
        skipped_entries = state.get("skipped_entries", [])
        manifest = NormalizedL4GenerationManifest(
            document_id=inventory.plan_result.document_id,
            source_file_name=inventory.plan_result.source_file_name,
            generation_status=_generation_status(
                generated_count=len(generated_entries),
                eligible_count=len(inventory.eligible_packages),
                blocked_count=len(blocked_entries),
            ),
            generated_l4_count=len(generated_entries),
            generated_l4_documents=generated_entries,
            blocked_candidates=blocked_entries,
            skipped_candidates=skipped_entries,
            review_flags=state.get("run_review_flags", []),
            metadata={
                "planning_status": inventory.plan_result.planning_status.value,
                "document_role": inventory.plan_result.document_role.primary_role.value,
                "input_fingerprint": inventory.input_fingerprint,
                "ai_attempted": self.generator is not None
                and bool(inventory.eligible_packages),
                "ai_model_name": self.generator.model_name if self.generator is not None else None,
            },
        )
        diagnostics = {
            "candidate_count": len(inventory.plan_result.candidate_contexts),
            "eligible_candidate_count": len(inventory.eligible_packages),
            "generated_l4_count": len(generated_entries),
            "blocked_candidate_count": len(blocked_entries),
            "skipped_candidate_count": len(skipped_entries),
            "ai_provider": "openai",
            "ai_model_name": self.generator.model_name if self.generator is not None else None,
            "candidate_diagnostics": state.get("candidate_diagnostics", []),
            "upstream_diagnostics": inventory.diagnostics,
        }
        final_manifest = write_manifest_and_diagnostics(
            manifest=manifest,
            output_dir=Path(state["output_dir"]),
            diagnostics=diagnostics,
        )
        return {**state, "final_manifest": final_manifest}

    def _process_candidate(self, package: CandidateGenerationPackage) -> dict[str, Any]:
        if self.generator is None:
            flags = [
                _review_flag(
                    code=NormalizedL4ReviewFlagCode.AI_GENERATION_FAILED,
                    severity=IssueSeverity.ERROR,
                    candidate_id=package.candidate_id,
                    message=(
                        "OpenAI generator is unavailable. Configure OPENAI_API_KEY or "
                        "SST_OPENAI_API_KEY and keep AI generation enabled."
                    ),
                    source_evidence=package.generation_plan.source_traceability,
                )
            ]
            return {
                "document": None,
                "blocked_reason": "AI generator unavailable.",
                "review_flags": flags,
                "diagnostics": {
                    "candidate_id": package.candidate_id,
                    "ai_attempted": False,
                    "retry_count": 0,
                    "repair_count": 0,
                    "failure_reason": "AI generator unavailable.",
                },
            }

        previous_error: str | None = None
        failure_stage: str | None = None
        max_attempts = getattr(self.settings, "normalized_l4_generation_ai_max_retries", 2) + 1
        last_flags: list[NormalizedL4ReviewFlag] = []
        for attempt_number in range(1, max_attempts + 1):
            try:
                ai_output = self.generator.generate(
                    package=package,
                    previous_error=previous_error,
                )
                document, flags, repair_count = self._validate_repair_and_build_document(
                    package=package,
                    ai_output=NormalizedL4AIOutput.model_validate(ai_output),
                    retry_count=attempt_number - 1,
                )
                validate_generated_document(document=document, package=package)
                return {
                    "document": document,
                    "blocked_reason": "",
                    "review_flags": flags,
                    "diagnostics": {
                        "candidate_id": package.candidate_id,
                        "ai_attempted": True,
                        "retry_count": attempt_number - 1,
                        "repair_count": repair_count,
                        "document_status": document.document_status.value,
                        "failure_reason": None,
                    },
                }
            except (ValidationError, ValueError, TypeError) as exc:
                previous_error = f"{type(exc).__name__}: {exc}"
                failure_stage = "output_validation"
                last_flags = [
                    _review_flag(
                        code=NormalizedL4ReviewFlagCode.AI_GENERATION_FAILED,
                        severity=IssueSeverity.ERROR,
                        candidate_id=package.candidate_id,
                        message=previous_error,
                        source_evidence=package.generation_plan.source_traceability,
                    )
                ]
                logger.warning(
                    "Normalized L4 AI output failed validation.",
                    extra={
                        "candidate_id": package.candidate_id,
                        "attempt_number": attempt_number,
                    },
                )
            except Exception as exc:  # pragma: no cover - provider/runtime failure path
                previous_error = _provider_error_message(exc)
                non_retryable = _is_non_retryable_provider_error(exc)
                failure_stage = (
                    "provider_non_retryable"
                    if non_retryable
                    else "provider_invocation"
                )
                last_flags = [
                    _review_flag(
                        code=NormalizedL4ReviewFlagCode.AI_GENERATION_FAILED,
                        severity=IssueSeverity.ERROR,
                        candidate_id=package.candidate_id,
                        message=previous_error,
                        source_evidence=package.generation_plan.source_traceability,
                    )
                ]
                logger.debug(
                    "Normalized L4 AI provider invocation failed.",
                    extra={
                        "candidate_id": package.candidate_id,
                        "attempt_number": attempt_number,
                        "provider_error": previous_error,
                    },
                )
                if non_retryable:
                    logger.warning(
                        "Normalized L4 AI provider returned a non-retryable error.",
                        extra={
                            "candidate_id": package.candidate_id,
                            "attempt_number": attempt_number,
                            "provider_error": previous_error,
                        },
                    )
                    return {
                        "document": None,
                        "blocked_reason": previous_error,
                        "review_flags": last_flags,
                        "diagnostics": {
                            "candidate_id": package.candidate_id,
                            "ai_attempted": True,
                            "retry_count": attempt_number - 1,
                            "repair_count": 0,
                            "failure_stage": failure_stage,
                            "non_retryable": True,
                            "failure_reason": previous_error,
                        },
                    }

        logger.warning(
            "Normalized L4 AI generation retry limit exhausted.",
            extra={
                "candidate_id": package.candidate_id,
                "retry_count": max_attempts - 1,
                "failure_stage": failure_stage,
            },
        )
        exhausted = _review_flag(
            code=NormalizedL4ReviewFlagCode.RETRY_EXHAUSTED,
            severity=IssueSeverity.ERROR,
            candidate_id=package.candidate_id,
            message="AI generation retry limit exhausted.",
            source_evidence=package.generation_plan.source_traceability,
        )
        return {
            "document": None,
            "blocked_reason": previous_error or "AI generation retry limit exhausted.",
            "review_flags": [*last_flags, exhausted],
            "diagnostics": {
                "candidate_id": package.candidate_id,
                "ai_attempted": True,
                "retry_count": max_attempts - 1,
                "repair_count": 0,
                "failure_stage": failure_stage,
                "failure_reason": previous_error,
            },
        }

    def _validate_repair_and_build_document(
        self,
        *,
        package: CandidateGenerationPackage,
        ai_output: NormalizedL4AIOutput,
        retry_count: int,
    ) -> tuple[NormalizedL4Document, list[NormalizedL4ReviewFlag], int]:
        quality, flags = build_quality_validation(
            ai_output=ai_output,
            package=package,
            normalized_text=ai_output.l4_normalized_text,
            repair_attempt_count=0,
        )
        repair_count = 0
        if should_repair_quality(quality):
            max_repairs = getattr(
                self.settings,
                "normalized_l4_generation_repair_max_retries",
                1,
            )
            while repair_count < max_repairs and should_repair_quality(quality):
                repair_count += 1
                ai_output = self.generator.generate(
                    package=package,
                    previous_error="Quality validation failed.",
                    validation_findings=_finding_messages(quality),
                    existing_output=ai_output.model_dump(mode="json"),
                )
                ai_output = NormalizedL4AIOutput.model_validate(ai_output)
                quality, flags = build_quality_validation(
                    ai_output=ai_output,
                    package=package,
                    normalized_text=ai_output.l4_normalized_text,
                    repair_attempt_count=repair_count,
                )
        document = self._build_document(
            package=package,
            ai_output=ai_output,
            quality=quality,
            review_flags=flags,
            retry_count=retry_count,
            repair_count=repair_count,
        )
        return document, flags, repair_count

    def _build_document(
        self,
        *,
        package: CandidateGenerationPackage,
        ai_output: NormalizedL4AIOutput,
        quality,
        review_flags: list[NormalizedL4ReviewFlag],
        retry_count: int,
        repair_count: int,
    ) -> NormalizedL4Document:
        plan = package.generation_plan
        image_registry = _image_registry(package, ai_output)
        table_registry = _table_registry(package)
        support_information = SupportInformation(
            introduction_purpose=NormalizedTextBlock(
                normalized_text=ai_output.introduction_purpose.normalized_text,
                metadata={
                    "context_block_ids": ai_output.introduction_purpose.context_block_ids
                },
            ),
            sub_process_general_concepts=NormalizedTextBlock(
                normalized_text=ai_output.sub_process_general_concepts.normalized_text,
                metadata={
                    "context_block_ids": ai_output.sub_process_general_concepts.context_block_ids
                },
            ),
            exceptions_and_troubleshooting=NormalizedTextBlock(
                normalized_text=ai_output.exceptions_and_troubleshooting.normalized_text,
                metadata={
                    "context_block_ids": (
                        ai_output.exceptions_and_troubleshooting.context_block_ids
                    )
                },
            ),
            appendix=NormalizedTextBlock(
                normalized_text=ai_output.appendix.normalized_text,
                metadata={"context_block_ids": ai_output.appendix.context_block_ids},
            ),
        )
        instructional = L4InstructionalInformation(
            primary_action=plan.primary_action or plan.proposed_title,
            primary_t_code_or_app=plan.primary_t_code_or_app,
            normalized_text=ai_output.l4_normalized_text,
            images=image_registry,
            tables=table_registry,
            metadata={
                "covered_step_group_ids": ai_output.covered_step_group_ids,
                "covered_context_block_ids": ai_output.covered_context_block_ids,
            },
        )
        document_status = document_status_from_quality(quality)
        return NormalizedL4Document(
            l4_document_id=f"l4-{plan.candidate_id}",
            candidate_id=plan.candidate_id,
            generation_plan_id=plan.plan_id,
            source_document_id=package.document_id,
            source_file_name=package.source_file_name,
            document_status=document_status,
            l4_title=ai_output.l4_title or plan.proposed_title,
            support_information=support_information,
            l4_information=instructional,
            traceability=_traceability(package, ai_output),
            quality_validation=quality,
            review_flags=review_flags,
            metadata=NormalizedL4Metadata(
                source_file_type=package.source_file_type,
                page_count=package.page_count,
                processed_text_path=package.processed_text_path,
                processed_images_dir=package.processed_images_dir,
                source_document_id=package.document_id,
                source_schema_version=package.source_schema_version,
                used_ai=True,
                ai_model_name=self.generator.model_name if self.generator is not None else None,
                retry_count=retry_count,
                repair_attempt_count=repair_count,
                notes=[*ai_output.warnings_or_uncertainties],
            ),
        )


def _generation_status(
    *,
    generated_count: int,
    eligible_count: int,
    blocked_count: int,
) -> GenerationStatus:
    if generated_count == 0 and eligible_count == 0:
        return GenerationStatus.EMPTY
    if generated_count == 0 and blocked_count:
        return GenerationStatus.BLOCKED
    if generated_count and blocked_count:
        return GenerationStatus.PARTIAL
    return GenerationStatus.COMPLETED


def _provider_error_message(exc: Exception) -> str:
    details: list[str] = []
    status_code = getattr(exc, "status_code", None)
    error_code = _provider_error_code(exc)
    if status_code is not None:
        details.append(f"status_code={status_code}")
    if error_code:
        details.append(f"code={error_code}")
    raw_message = _redact_provider_message(str(exc))
    if raw_message:
        details.append(raw_message)
    detail = "; ".join(details) or "provider invocation failed"
    return f"{type(exc).__name__}: {_truncate_provider_message(detail)}"


def _is_non_retryable_provider_error(exc: Exception) -> bool:
    error_code = _provider_error_code(exc)
    if error_code in NON_RETRYABLE_PROVIDER_ERROR_CODES:
        return True
    status_code = getattr(exc, "status_code", None)
    return status_code in NON_RETRYABLE_PROVIDER_STATUS_CODES


def _provider_error_code(exc: Exception) -> str | None:
    error_code = getattr(exc, "code", None)
    if error_code:
        return str(error_code)
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        error_body = body.get("error", body)
        if isinstance(error_body, Mapping):
            nested_code = error_body.get("code")
            if nested_code:
                return str(nested_code)
    return None


def _redact_provider_message(value: str) -> str:
    redacted = re.sub(r"\s+", " ", value).strip()
    for pattern in SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def _truncate_provider_message(value: str) -> str:
    if len(value) <= PROVIDER_ERROR_MESSAGE_LIMIT:
        return value
    return value[: PROVIDER_ERROR_MESSAGE_LIMIT - 3].rstrip() + "..."


def _image_registry(
    package: CandidateGenerationPackage,
    ai_output: NormalizedL4AIOutput,
) -> dict[str, ImageRegistryItem]:
    planned_by_id = {image.image_id: image for image in package.planned_images}
    registry: dict[str, ImageRegistryItem] = {}
    for placement in ai_output.image_placements:
        planned = planned_by_id[placement.image_id]
        inventory = package.image_inventory.get(placement.image_id)
        registry[placement.image_id] = ImageRegistryItem(
            image_id=placement.image_id,
            placeholder=placement.placeholder,
            path=_image_path(inventory, placement.image_id),
            source_page=planned.source_page,
            placement_type=planned.placement_type.value,
            target_section_id=planned.target_section_id,
            target_step_group_id=planned.target_step_group_id,
            instructional_purpose=planned.instructional_purpose,
            visual_description=inventory.visual_description if inventory is not None else None,
            metadata=inventory.metadata if inventory is not None else {},
            traceability=_merge_traceability(
                placement.source_traceability,
                SourceTraceability(
                    source_pages=[planned.source_page],
                    image_ids=[placement.image_id],
                    image_placeholders=[placement.placeholder],
                ),
            ),
        )
    return registry


def _table_registry(package: CandidateGenerationPackage) -> dict[str, TableRegistryItem]:
    registry = {}
    for table in package.planned_tables:
        traceability = _traceability_for_planned_table(package, table.table_id)
        source_pages = traceability.source_pages or [table.source_page]
        registry[table.table_id] = TableRegistryItem(
            table_id=table.table_id,
            source_page=source_pages[0],
            placement_type=table.placement_type.value,
            target_section_id=table.target_section_id,
            target_step_group_id=table.target_step_group_id,
            instructional_purpose=_table_instructional_purpose(package, table.table_id)
            or table.instructional_purpose,
            normalized_summary=None,
            traceability=traceability,
        )
    return registry


def _traceability_for_planned_table(
    package: CandidateGenerationPackage,
    table_id: str,
) -> SourceTraceability:
    blocks = [
        block for block in package.context_blocks if table_id in block.traceability.table_ids
    ]
    required_blocks = [
        block
        for block in blocks
        if block.requirement
        in {ContextBlockRequirement.REQUIRED, ContextBlockRequirement.REVIEW_REQUIRED}
    ]
    traces = [block.traceability for block in (required_blocks or blocks)]
    if not traces:
        return SourceTraceability(table_ids=[table_id])
    merged = _merge_many_traceability(traces)
    return _merge_traceability(merged, SourceTraceability(table_ids=[table_id]))


def _table_instructional_purpose(
    package: CandidateGenerationPackage,
    table_id: str,
) -> str | None:
    summaries = [
        block.content_summary
        for block in sorted(
            [
                block
                for block in package.context_blocks
                if table_id in block.traceability.table_ids
                and block.requirement
                in {ContextBlockRequirement.REQUIRED, ContextBlockRequirement.REVIEW_REQUIRED}
            ],
            key=_context_sort_key,
        )
    ]
    if not summaries:
        return None
    return " ".join(summaries[:8])


def _context_sort_key(block) -> tuple[int, int, str]:
    page_number = block.traceability.source_pages[0] if block.traceability.source_pages else 999_999
    ordering_hint = block.ordering_hint if block.ordering_hint is not None else 999_999
    return (page_number, ordering_hint, block.context_block_id)


def _traceability(
    package: CandidateGenerationPackage,
    ai_output: NormalizedL4AIOutput,
) -> NormalizedL4Traceability:
    plan = package.generation_plan
    return NormalizedL4Traceability(
        introduction_purpose=_trace_ref(
            package=package,
            traceability=ai_output.introduction_purpose.source_traceability,
            context_block_ids=ai_output.introduction_purpose.context_block_ids,
        ),
        sub_process_general_concepts=_trace_ref(
            package=package,
            traceability=ai_output.sub_process_general_concepts.source_traceability,
            context_block_ids=ai_output.sub_process_general_concepts.context_block_ids,
        ),
        exceptions_and_troubleshooting=_trace_ref(
            package=package,
            traceability=ai_output.exceptions_and_troubleshooting.source_traceability,
            context_block_ids=ai_output.exceptions_and_troubleshooting.context_block_ids,
        ),
        appendix=_trace_ref(
            package=package,
            traceability=ai_output.appendix.source_traceability,
            context_block_ids=ai_output.appendix.context_block_ids,
        ),
        l4_instructional_content=TraceabilityReference(
            candidate_id=plan.candidate_id,
            generation_plan_id=plan.plan_id,
            context_block_ids=ai_output.l4_context_block_ids,
            source_traceability=ai_output.l4_source_traceability,
            image_ids=[image.image_id for image in ai_output.image_placements],
            table_ids=[table.table_id for table in package.planned_tables],
        ),
        image_placements={
            image.image_id: TraceabilityReference(
                candidate_id=plan.candidate_id,
                generation_plan_id=plan.plan_id,
                context_block_ids=[],
                source_traceability=image.source_traceability,
                image_ids=[image.image_id],
                table_ids=[],
            )
            for image in ai_output.image_placements
        },
        validation_statements=[
            TraceabilityReference(
                candidate_id=plan.candidate_id,
                generation_plan_id=plan.plan_id,
                context_block_ids=plan.validation_context_block_ids,
                source_traceability=_traceability_for_context_ids(
                    package, plan.validation_context_block_ids
                ),
            )
        ],
        warnings_and_tips=[
            TraceabilityReference(
                candidate_id=plan.candidate_id,
                generation_plan_id=plan.plan_id,
                context_block_ids=plan.warning_context_block_ids,
                source_traceability=_traceability_for_context_ids(
                    package, plan.warning_context_block_ids
                ),
            )
        ],
    )


def _trace_ref(
    *,
    package: CandidateGenerationPackage,
    traceability: SourceTraceability,
    context_block_ids: list[str],
) -> TraceabilityReference:
    return TraceabilityReference(
        candidate_id=package.candidate_id,
        generation_plan_id=package.plan_id,
        context_block_ids=context_block_ids,
        source_traceability=(
            traceability
            if _has_traceability(traceability)
            else _traceability_for_context_ids(package, context_block_ids)
        ),
    )


def _traceability_for_context_ids(
    package: CandidateGenerationPackage,
    context_block_ids: list[str],
) -> SourceTraceability:
    traces = [
        package.context_blocks_by_id[block_id].traceability
        for block_id in context_block_ids
        if block_id in package.context_blocks_by_id
    ]
    return _merge_many_traceability(traces)


def _merge_many_traceability(traces: list[SourceTraceability]) -> SourceTraceability:
    merged = SourceTraceability()
    for trace in traces:
        merged = _merge_traceability(merged, trace)
    return merged


def _merge_traceability(
    left: SourceTraceability,
    right: SourceTraceability,
) -> SourceTraceability:
    return SourceTraceability(
        source_pages=sorted(set(left.source_pages + right.source_pages)),
        source_unit_ids=sorted(set(left.source_unit_ids + right.source_unit_ids)),
        text_span_ids=sorted(set(left.text_span_ids + right.text_span_ids)),
        evidence_ids=sorted(set(left.evidence_ids + right.evidence_ids)),
        boundary_range_ids=sorted(set(left.boundary_range_ids + right.boundary_range_ids)),
        image_ids=sorted(set(left.image_ids + right.image_ids)),
        image_placeholders=sorted(set(left.image_placeholders + right.image_placeholders)),
        table_ids=sorted(set(left.table_ids + right.table_ids)),
    )


def _has_traceability(traceability: SourceTraceability) -> bool:
    return any(
        [
            traceability.source_pages,
            traceability.source_unit_ids,
            traceability.evidence_ids,
            traceability.image_ids,
            traceability.table_ids,
        ]
    )


def _image_path(inventory: ImageInventoryItem | None, image_id: str) -> str:
    return inventory.path if inventory is not None else image_id


def _finding_messages(quality) -> list[str]:
    findings = [
        *quality.completeness.findings,
        *quality.groundedness.findings,
        *quality.procedure_integrity.findings,
        *quality.image_placement.findings,
    ]
    return [f"{finding.code.value}: {finding.message}" for finding in findings]


def _review_flag(
    *,
    code: NormalizedL4ReviewFlagCode,
    severity: IssueSeverity,
    candidate_id: str,
    message: str,
    source_evidence: SourceTraceability,
) -> NormalizedL4ReviewFlag:
    return NormalizedL4ReviewFlag(
        code=code,
        severity=severity,
        message=message,
        candidate_id=candidate_id,
        source_evidence=source_evidence,
        recommended_action="Resolve AI generation failure before marking this L4 ready for DOCX.",
    )
