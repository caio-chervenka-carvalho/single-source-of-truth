"""Support-context classification and L4 generation-plan service."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Protocol

from pydantic import ValidationError

from configuration.settings import Settings

from ..contracts.support_context_and_l4_generation_plan import (
    SupportContextAndL4PlanResult,
)
from .inventory import build_planning_document_inventory
from .prompts import SYSTEM_PROMPT, build_human_prompt
from .reconciliation import build_reconciled_result, normalize_ai_result
from .state import SupportContextPlanningGraphState
from .validators import (
    validate_support_context_planning_inputs,
    validate_support_context_planning_result,
)

logger = logging.getLogger(__name__)


class SupportContextPlanner(Protocol):
    """Structured AI planner interface for support-context and L4 planning."""

    model_name: str

    def plan(
        self,
        *,
        inventory,
        previous_error: str | None = None,
    ) -> SupportContextAndL4PlanResult:
        """Return a strict support-context and L4 plan result."""


class LangChainSupportContextPlanner:
    """LangChain OpenAI structured-output planner."""

    def __init__(
        self,
        *,
        model_name: str,
        api_key: str | None = None,
        timeout_seconds: float | None = None,
        provider_max_retries: int = 0,
    ) -> None:
        """Create a structured OpenAI planner without logging secrets."""

        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {"model": model_name, "temperature": 0}
        if api_key:
            kwargs["api_key"] = api_key
        if timeout_seconds is not None:
            kwargs["timeout"] = timeout_seconds
        kwargs["max_retries"] = provider_max_retries
        llm = ChatOpenAI(**kwargs)
        self._structured_llm = llm.with_structured_output(SupportContextAndL4PlanResult)
        self.model_name = model_name

    def plan(
        self,
        *,
        inventory,
        previous_error: str | None = None,
    ) -> SupportContextAndL4PlanResult:
        """Invoke OpenAI through LangChain and validate the structured response."""

        messages = [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                build_human_prompt(
                    inventory=inventory,
                    previous_error=previous_error,
                ),
            ),
        ]
        response = self._structured_llm.invoke(messages)
        if isinstance(response, SupportContextAndL4PlanResult):
            return response
        return SupportContextAndL4PlanResult.model_validate(response)


class SupportContextAndL4PlanningService:
    """Classify support context and build downstream L4 generation plans."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        planner: SupportContextPlanner | None = None,
    ) -> None:
        self._settings_were_provided = settings is not None
        self.settings = settings or Settings()
        self.planner = planner or self._build_default_planner()
        self._graph = self._build_graph()

    def build(
        self,
        *,
        boundary_artifact: Mapping[str, Any],
        boundary_diagnostics_artifact: Mapping[str, Any],
        document_text: str,
        payload: Mapping[str, Any],
    ) -> SupportContextAndL4PlanResult:
        """Classify context and create generation plans."""

        logger.info("Starting support-context classification and L4 planning.")
        state = self._graph.invoke(
            {
                "boundary_artifact": boundary_artifact,
                "boundary_diagnostics_artifact": boundary_diagnostics_artifact,
                "document_text": document_text,
                "payload": payload,
            }
        )
        result = state["final_result"]
        logger.info(
            "Completed support-context classification and L4 planning.",
            extra={
                "document_id": result.document_id,
                "planning_status": result.planning_status,
                "generation_plan_count": len(result.generation_plans),
                "fallback_used": result.metadata.fallback_used,
            },
        )
        return result

    def _build_default_planner(self) -> SupportContextPlanner | None:
        if not self._settings_were_provided:
            return None
        if not getattr(self.settings, "enable_ai_support_context_and_l4_planning", False):
            return None
        if self.settings.openai_api_key is None:
            return None
        return LangChainSupportContextPlanner(
            model_name=self.settings.openai_model,
            api_key=self.settings.openai_api_key.get_secret_value(),
            timeout_seconds=self.settings.openai_timeout_seconds,
            provider_max_retries=self.settings.openai_provider_max_retries,
        )

    def _build_graph(self):
        from langgraph.graph import END, StateGraph

        graph = StateGraph(SupportContextPlanningGraphState)
        graph.add_node("validate_inputs", self._validate_inputs_node)
        graph.add_node("build_inventory", self._build_inventory_node)
        graph.add_node("plan_with_ai", self._plan_with_ai_node)
        graph.add_node("repair_or_retry", self._repair_or_retry_node)
        graph.add_node("finalize", self._finalize_node)

        graph.set_entry_point("validate_inputs")
        graph.add_edge("validate_inputs", "build_inventory")
        graph.add_edge("build_inventory", "plan_with_ai")
        graph.add_conditional_edges(
            "plan_with_ai",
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

    def _validate_inputs_node(
        self,
        state: SupportContextPlanningGraphState,
    ) -> SupportContextPlanningGraphState:
        parsed_inputs = validate_support_context_planning_inputs(
            boundary_artifact=state["boundary_artifact"],
            boundary_diagnostics_artifact=state["boundary_diagnostics_artifact"],
            document_text=state["document_text"],
            payload=state["payload"],
        )
        return {
            **state,
            "parsed_inputs": parsed_inputs,
            "retry_count": 0,
            "ai_error": "",
            "ai_validation_failures": [],
        }

    def _build_inventory_node(
        self,
        state: SupportContextPlanningGraphState,
    ) -> SupportContextPlanningGraphState:
        inventory = build_planning_document_inventory(
            boundaries=state["parsed_inputs"].boundaries,
            boundary_artifact=state["boundary_artifact"],
            document_text=state["document_text"],
            payload=state["payload"],
        )
        return {**state, "inventory": inventory}

    def _plan_with_ai_node(
        self,
        state: SupportContextPlanningGraphState,
    ) -> SupportContextPlanningGraphState:
        if self.planner is None:
            return {**state, "ai_error": "AI support-context planner unavailable."}
        return self._call_planner(state, retry_count=state.get("retry_count", 0))

    def _repair_or_retry_node(
        self,
        state: SupportContextPlanningGraphState,
    ) -> SupportContextPlanningGraphState:
        retry_count = state.get("retry_count", 0) + 1
        return self._call_planner(state, retry_count=retry_count)

    def _call_planner(
        self,
        state: SupportContextPlanningGraphState,
        *,
        retry_count: int,
    ) -> SupportContextPlanningGraphState:
        try:
            proposed = self.planner.plan(
                inventory=state["inventory"],
                previous_error=state.get("ai_error") or None,
            )
            normalized = normalize_ai_result(
                proposed=proposed,
                inputs=state["parsed_inputs"],
                inventory=state["inventory"],
                payload=state["payload"],
                retry_count=retry_count,
                notes=[
                    "AI support-context planner produced the accepted result.",
                    f"input_fingerprint={state['inventory'].input_fingerprint}",
                ],
            )
            if self.planner is not None:
                normalized.metadata.ai_model_name = self.planner.model_name
            validate_support_context_planning_result(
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
            error = f"{type(exc).__name__}: {exc}"
            logger.warning("AI support-context planning output failed validation.")
            return {
                **state,
                "ai_error": error,
                "retry_count": retry_count,
                "ai_validation_failures": [*state.get("ai_validation_failures", []), error],
            }
        except Exception as exc:  # pragma: no cover - provider/runtime failure path
            error = f"{type(exc).__name__}: provider invocation failed"
            logger.warning("AI support-context planning invocation failed.")
            return {
                **state,
                "ai_error": error,
                "retry_count": retry_count,
                "ai_validation_failures": [*state.get("ai_validation_failures", []), error],
            }

    def _route_after_ai(self, state: SupportContextPlanningGraphState) -> str:
        if state.get("ai_result") is not None:
            return "finalize"
        if (
            self.planner is not None
            and state.get("retry_count", 0)
            < self.settings.support_context_and_l4_planning_ai_max_retries
        ):
            return "repair"
        return "finalize"

    def _finalize_node(
        self,
        state: SupportContextPlanningGraphState,
    ) -> SupportContextPlanningGraphState:
        ai_result = state.get("ai_result")
        if ai_result is not None:
            return {**state, "final_result": ai_result}

        ai_attempted = self.planner is not None
        fallback_reason = state.get("ai_error") or "AI support-context planner unavailable."
        result = build_reconciled_result(
            inputs=state["parsed_inputs"],
            inventory=state["inventory"],
            payload=state["payload"],
            used_ai=False,
            fallback_used=True,
            retry_count=state.get("retry_count", 0),
            ai_attempted=ai_attempted,
            fallback_reason=fallback_reason,
            ai_validation_failures=state.get("ai_validation_failures", []),
            notes=[
                "Deterministic support-context classification and L4 planning used.",
                f"input_fingerprint={state['inventory'].input_fingerprint}",
            ],
        )
        validate_support_context_planning_result(
            result=result,
            inputs=state["parsed_inputs"],
            inventory=state["inventory"],
        )
        return {**state, "final_result": result}
