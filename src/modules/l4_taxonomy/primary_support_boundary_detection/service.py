"""Primary/supporting process separation and boundary-detection service."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Protocol

from pydantic import ValidationError

from configuration.settings import Settings

from ..contracts.primary_support_boundary_detection import PrimarySupportBoundaryResult
from .inventory import build_document_inventory
from .prompts import SYSTEM_PROMPT, build_human_prompt
from .reconciliation import build_reconciled_result, normalize_ai_result
from .state import BoundaryGraphState
from .validators import (
    validate_primary_support_boundary_inputs,
    validate_primary_support_boundary_result,
)

logger = logging.getLogger(__name__)


class BoundaryResolver(Protocol):
    """Structured AI resolver interface for primary/support boundary detection."""

    model_name: str

    def resolve(
        self,
        *,
        inventory,
        candidates,
        previous_error: str | None = None,
    ) -> PrimarySupportBoundaryResult:
        """Return a strict primary/support boundary result."""


class LangChainBoundaryResolver:
    """LangChain OpenAI structured-output boundary resolver."""

    def __init__(self, *, model_name: str, api_key: str | None = None) -> None:
        """Create a structured OpenAI resolver without logging secrets."""

        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {"model": model_name, "temperature": 0}
        if api_key:
            kwargs["api_key"] = api_key
        llm = ChatOpenAI(**kwargs)
        self._structured_llm = llm.with_structured_output(PrimarySupportBoundaryResult)
        self.model_name = model_name

    def resolve(
        self,
        *,
        inventory,
        candidates,
        previous_error: str | None = None,
    ) -> PrimarySupportBoundaryResult:
        """Invoke OpenAI through LangChain and validate the structured response."""

        messages = [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                build_human_prompt(
                    inventory=inventory,
                    candidates=candidates,
                    previous_error=previous_error,
                ),
            ),
        ]
        response = self._structured_llm.invoke(messages)
        if isinstance(response, PrimarySupportBoundaryResult):
            return response
        return PrimarySupportBoundaryResult.model_validate(response)


class PrimarySupportBoundaryService:
    """Resolve primary/supporting roles and final candidate boundaries."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        boundary_resolver: BoundaryResolver | None = None,
    ) -> None:
        self._settings_were_provided = settings is not None
        self.settings = settings or Settings()
        self.boundary_resolver = boundary_resolver or self._build_default_resolver()
        self._graph = self._build_graph()

    def resolve(
        self,
        *,
        classification_artifact: Mapping[str, Any],
        candidate_artifact: Mapping[str, Any],
        diagnostics_artifact: Mapping[str, Any],
        document_text: str,
        payload: Mapping[str, Any],
    ) -> PrimarySupportBoundaryResult:
        """Resolve primary/supporting relationships and exact boundaries."""

        logger.info("Starting primary/support boundary detection.")
        state = self._graph.invoke(
            {
                "classification_artifact": classification_artifact,
                "candidate_artifact": candidate_artifact,
                "diagnostics_artifact": diagnostics_artifact,
                "document_text": document_text,
                "payload": payload,
            }
        )
        result = state["final_result"]
        logger.info(
            "Completed primary/support boundary detection.",
            extra={
                "document_id": result.document_id,
                "resolution_status": result.resolution_status,
                "candidate_count": len(result.candidate_resolutions),
            },
        )
        return result

    def _build_default_resolver(self) -> BoundaryResolver | None:
        if not self._settings_were_provided:
            return None
        if not getattr(self.settings, "enable_ai_primary_support_boundary_detection", False):
            return None
        if self.settings.openai_api_key is None:
            return None
        return LangChainBoundaryResolver(
            model_name=self.settings.openai_model,
            api_key=self.settings.openai_api_key.get_secret_value(),
        )

    def _build_graph(self):
        from langgraph.graph import END, StateGraph

        graph = StateGraph(BoundaryGraphState)
        graph.add_node("validate_inputs", self._validate_inputs_node)
        graph.add_node("build_inventory", self._build_inventory_node)
        graph.add_node("resolve_with_ai", self._resolve_with_ai_node)
        graph.add_node("repair_or_retry", self._repair_or_retry_node)
        graph.add_node("finalize", self._finalize_node)

        graph.set_entry_point("validate_inputs")
        graph.add_edge("validate_inputs", "build_inventory")
        graph.add_edge("build_inventory", "resolve_with_ai")
        graph.add_conditional_edges(
            "resolve_with_ai",
            self._route_after_ai,
            {"repair": "repair_or_retry", "finalize": "finalize"},
        )
        graph.add_conditional_edges(
            "repair_or_retry",
            self._route_after_ai,
            {"repair": "repair_or_retry", "finalize": "finalize"},
        )
        graph.add_edge("finalize", END)
        return graph.compile()

    def _validate_inputs_node(self, state: BoundaryGraphState) -> BoundaryGraphState:
        parsed_inputs = validate_primary_support_boundary_inputs(
            classification_artifact=state["classification_artifact"],
            candidate_artifact=state["candidate_artifact"],
            diagnostics_artifact=state["diagnostics_artifact"],
            document_text=state["document_text"],
            payload=state["payload"],
        )
        return {**state, "parsed_inputs": parsed_inputs, "retry_count": 0, "ai_error": ""}

    def _build_inventory_node(self, state: BoundaryGraphState) -> BoundaryGraphState:
        parsed = state["parsed_inputs"]
        inventory = build_document_inventory(
            document_text=state["document_text"],
            payload=state["payload"],
            page_count=parsed.page_count,
            document_id=parsed.candidates.document_id,
            source_file_name=parsed.candidates.source_file_name,
            candidate_artifact=state["candidate_artifact"],
            classification_artifact=state["classification_artifact"],
        )
        return {**state, "inventory": inventory}

    def _resolve_with_ai_node(self, state: BoundaryGraphState) -> BoundaryGraphState:
        if self.boundary_resolver is None:
            return {**state, "ai_error": "AI boundary resolver unavailable."}
        return self._call_resolver(state, retry_count=state.get("retry_count", 0))

    def _repair_or_retry_node(self, state: BoundaryGraphState) -> BoundaryGraphState:
        retry_count = state.get("retry_count", 0) + 1
        return self._call_resolver(state, retry_count=retry_count)

    def _call_resolver(
        self,
        state: BoundaryGraphState,
        *,
        retry_count: int,
    ) -> BoundaryGraphState:
        try:
            proposed = self.boundary_resolver.resolve(
                inventory=state["inventory"],
                candidates=state["parsed_inputs"].candidates,
                previous_error=state.get("ai_error") or None,
            )
            normalized = normalize_ai_result(
                proposed=proposed,
                inputs=state["parsed_inputs"],
                inventory=state["inventory"],
                payload=state["payload"],
                retry_count=retry_count,
                notes=[
                    "AI primary/support boundary resolver produced the accepted result.",
                    f"input_fingerprint={state['inventory'].input_fingerprint}",
                ],
            )
            if self.boundary_resolver is not None:
                normalized.metadata.ai_model_name = self.boundary_resolver.model_name
            validate_primary_support_boundary_result(
                result=normalized,
                inputs=state["parsed_inputs"],
                inventory=state["inventory"],
            )
            return {
                **state,
                "ai_result": normalized,
                "ai_error": "",
                "retry_count": retry_count,
            }
        except (ValidationError, ValueError, TypeError) as exc:
            logger.warning("AI primary/support boundary output failed validation.")
            return {
                **state,
                "ai_error": f"{type(exc).__name__}: {exc}",
                "retry_count": retry_count,
            }
        except Exception as exc:  # pragma: no cover - provider/runtime failure path
            logger.warning("AI primary/support boundary invocation failed.")
            return {
                **state,
                "ai_error": f"{type(exc).__name__}: provider invocation failed",
                "retry_count": retry_count,
            }

    def _route_after_ai(self, state: BoundaryGraphState) -> str:
        if state.get("ai_result") is not None:
            return "finalize"
        if (
            self.boundary_resolver is not None
            and state.get("retry_count", 0)
            < self.settings.primary_support_boundary_ai_max_retries
        ):
            return "repair"
        return "finalize"

    def _finalize_node(self, state: BoundaryGraphState) -> BoundaryGraphState:
        ai_result = state.get("ai_result")
        if ai_result is not None:
            return {**state, "final_result": ai_result}

        ai_attempted = self.boundary_resolver is not None
        fallback_reason = state.get("ai_error") or "AI resolver unavailable."
        result = build_reconciled_result(
            inputs=state["parsed_inputs"],
            inventory=state["inventory"],
            payload=state["payload"],
            used_ai=False,
            fallback_used=True,
            retry_count=state.get("retry_count", 0),
            ai_attempted=ai_attempted,
            fallback_reason=fallback_reason,
            notes=[
                "Deterministic primary/support boundary reconciliation used.",
                f"input_fingerprint={state['inventory'].input_fingerprint}",
            ],
        )
        validate_primary_support_boundary_result(
            result=result,
            inputs=state["parsed_inputs"],
            inventory=state["inventory"],
        )
        return {**state, "final_result": result}
