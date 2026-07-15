"""Run support-context classification and L4 planning for repository scenarios."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from configuration.settings import Settings  # noqa: E402
from modules.l4_taxonomy.support_context_and_l4_generation_plan.artifacts import (  # noqa: E402
    write_support_context_and_l4_plan_artifacts,
)
from modules.l4_taxonomy.support_context_and_l4_generation_plan.service import (  # noqa: E402
    SupportContextAndL4PlanningService,
)

SCENARIOS = {
    "single_l4": {
        "slug": "cfin_zfin60_job_aid",
        "input_dir": REPO_ROOT
        / "input_examples"
        / "l4_candidate_detection"
        / "single_l4"
        / "CFIN ZFIN60 job Aid",
    },
    "multi_l4": {
        "slug": "clearing_job_aids",
        "input_dir": REPO_ROOT
        / "input_examples"
        / "l4_candidate_detection"
        / "multi_l4"
        / "Clearing job aids",
    },
    "training_reference": {
        "slug": "a100_slide_deck",
        "input_dir": REPO_ROOT
        / "input_examples"
        / "l4_candidate_detection"
        / "training_reference"
        / "A100 slide deck",
    },
    "workshop_weak_source": {
        "slug": "bsr_control_2_crp_process",
        "input_dir": REPO_ROOT
        / "input_examples"
        / "l4_candidate_detection"
        / "workshop_weak_source"
        / "BSR – Control 2 & CRP Process",
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run support-context classification and L4 planning scenarios."
    )
    parser.add_argument(
        "--scenario",
        choices=[*SCENARIOS.keys(), "all"],
        default="all",
        help="Scenario to run. Defaults to all.",
    )
    parser.add_argument(
        "--use-ai",
        action="store_true",
        help="Use configured OpenAI planner. Defaults to deterministic fallback.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Artifact root. Defaults to the configured planning artifact root.",
    )
    args = parser.parse_args()

    settings = Settings()
    output_root = args.output_root or settings.support_context_and_l4_planning_artifact_root
    service = (
        SupportContextAndL4PlanningService(settings=settings)
        if args.use_ai
        else SupportContextAndL4PlanningService()
    )
    scenario_names = SCENARIOS.keys() if args.scenario == "all" else [args.scenario]
    for scenario in scenario_names:
        result = _run_scenario(service, scenario)
        result_path, diagnostics_path = write_support_context_and_l4_plan_artifacts(
            result=result,
            output_root=output_root,
            diagnostics={"scenario": scenario, "use_ai_requested": args.use_ai},
        )
        print(f"{scenario}: wrote {result_path} and {diagnostics_path}")
    return 0


def _run_scenario(
    service: SupportContextAndL4PlanningService,
    scenario: str,
):
    spec = SCENARIOS[scenario]
    slug = spec["slug"]
    input_dir = spec["input_dir"]
    boundary_root = REPO_ROOT / "artifacts" / "primary_support_boundary_detection"
    boundary = json.loads((boundary_root / scenario / f"{slug}.boundaries.json").read_text())
    diagnostics = json.loads((boundary_root / scenario / f"{slug}.diagnostics.json").read_text())
    document_text = (input_dir / "text.txt").read_text(errors="replace")
    payload = json.loads((input_dir / "payload.json").read_text())
    return service.build(
        boundary_artifact=boundary,
        boundary_diagnostics_artifact=diagnostics,
        document_text=document_text,
        payload=payload,
    )


if __name__ == "__main__":
    raise SystemExit(main())
