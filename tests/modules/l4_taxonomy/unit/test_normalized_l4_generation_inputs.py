"""Input validation tests for normalized L4 generation."""

from __future__ import annotations

import pytest
from normalized_l4_generation_helpers import INPUT_ROOT, scenario_inputs

from modules.l4_taxonomy.normalized_l4_generation.exceptions import (
    NormalizedL4GenerationInputError,
)
from modules.l4_taxonomy.normalized_l4_generation.validators import (
    validate_normalized_l4_generation_inputs,
)


def test_missing_plan_artifact_is_rejected() -> None:
    _plan, diagnostics, text, payload = scenario_inputs(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )

    with pytest.raises(NormalizedL4GenerationInputError, match="generation_plan_artifact"):
        validate_normalized_l4_generation_inputs(
            generation_plan_artifact={},
            generation_diagnostics_artifact=diagnostics,
            document_text=text,
            payload=payload,
        )


def test_plan_source_mismatch_is_rejected() -> None:
    plan, diagnostics, text, payload = scenario_inputs(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )
    payload = {**payload, "document_id": "different"}

    with pytest.raises(NormalizedL4GenerationInputError, match="payload document_id"):
        validate_normalized_l4_generation_inputs(
            generation_plan_artifact=plan,
            generation_diagnostics_artifact=diagnostics,
            document_text=text,
            payload=payload,
        )


def test_diagnostics_mismatch_is_rejected() -> None:
    plan, diagnostics, text, payload = scenario_inputs(
        "single_l4",
        "cfin_zfin60_job_aid",
        INPUT_ROOT / "single_l4" / "CFIN ZFIN60 job Aid",
    )
    diagnostics = {**diagnostics, "document_id": "different"}

    with pytest.raises(NormalizedL4GenerationInputError, match="diagnostics document_id"):
        validate_normalized_l4_generation_inputs(
            generation_plan_artifact=plan,
            generation_diagnostics_artifact=diagnostics,
            document_text=text,
            payload=payload,
        )
