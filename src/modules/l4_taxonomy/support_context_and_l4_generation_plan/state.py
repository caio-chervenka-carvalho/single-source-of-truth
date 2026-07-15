"""LangGraph state for support-context classification and L4 planning."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypedDict

from ..contracts.support_context_and_l4_generation_plan import (
    SupportContextAndL4PlanResult,
)
from .inventory import PlanningDocumentInventory
from .validators import ParsedPlanningInputs


class SupportContextPlanningGraphState(TypedDict, total=False):
    """State carried through the planning graph."""

    boundary_artifact: Mapping[str, Any]
    boundary_diagnostics_artifact: Mapping[str, Any]
    document_text: str
    payload: Mapping[str, Any]
    parsed_inputs: ParsedPlanningInputs
    inventory: PlanningDocumentInventory
    ai_result: SupportContextAndL4PlanResult
    ai_error: str
    ai_validation_failures: list[str]
    retry_count: int
    final_result: SupportContextAndL4PlanResult
