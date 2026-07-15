"""LangGraph state for primary/support boundary detection."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypedDict

from ..contracts.primary_support_boundary_detection import PrimarySupportBoundaryResult
from .inventory import DocumentInventory
from .validators import ParsedBoundaryInputs


class BoundaryGraphState(TypedDict, total=False):
    """State carried through the boundary-detection graph."""

    classification_artifact: Mapping[str, Any]
    candidate_artifact: Mapping[str, Any]
    diagnostics_artifact: Mapping[str, Any]
    document_text: str
    payload: Mapping[str, Any]
    parsed_inputs: ParsedBoundaryInputs
    inventory: DocumentInventory
    ai_result: PrimarySupportBoundaryResult
    ai_error: str
    retry_count: int
    final_result: PrimarySupportBoundaryResult
