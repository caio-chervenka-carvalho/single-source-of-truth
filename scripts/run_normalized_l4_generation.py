"""Run normalized L4 generation for repository scenarios."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from configuration.settings import Settings  # noqa: E402
from modules.l4_taxonomy.normalized_l4_generation.main import (  # noqa: E402
    generate_normalized_l4_documents,
)

SCENARIOS = {
    "single_l4": {
        "slug": "cfin_zfin60_job_aid",
        "output_slug": "cfin_zfin60",
        "input_dir": REPO_ROOT
        / "input_examples"
        / "l4_candidate_detection"
        / "single_l4"
        / "CFIN ZFIN60 job Aid",
    },
    "multi_l4": {
        "slug": "clearing_job_aids",
        "output_slug": "clearing_job_aids",
        "input_dir": REPO_ROOT
        / "input_examples"
        / "l4_candidate_detection"
        / "multi_l4"
        / "Clearing job aids",
    },
    "training_reference": {
        "slug": "a100_slide_deck",
        "output_slug": "a100_slide_deck",
        "input_dir": REPO_ROOT
        / "input_examples"
        / "l4_candidate_detection"
        / "training_reference"
        / "A100 slide deck",
    },
    "workshop_weak_source": {
        "slug": "bsr_control_2_crp_process",
        "output_slug": "bsr_control_2_crp_process",
        "input_dir": REPO_ROOT
        / "input_examples"
        / "l4_candidate_detection"
        / "workshop_weak_source"
        / "BSR – Control 2 & CRP Process",
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run normalized L4 generation scenarios.")
    parser.add_argument(
        "--scenario",
        choices=[*SCENARIOS.keys(), "all"],
        default="all",
        help="Scenario to run. Defaults to all.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Artifact root. Defaults to configured normalized L4 generation artifact root.",
    )
    args = parser.parse_args()

    settings = Settings()
    output_root = args.output_root or getattr(
        settings,
        "normalized_l4_generation_artifact_root",
        Path("artifacts/normalized_l4_generation"),
    )
    scenario_names = SCENARIOS.keys() if args.scenario == "all" else [args.scenario]
    for scenario in scenario_names:
        manifest = _run_scenario(
            scenario=scenario,
            output_root=output_root,
        )
        print(
            f"{scenario}: generated {manifest['generated_l4_count']} normalized L4 file(s); "
            f"manifest={manifest['manifest_path']}"
        )
    return 0


def _run_scenario(
    *,
    scenario: str,
    output_root: Path,
) -> dict:
    spec = SCENARIOS[scenario]
    slug = spec["slug"]
    input_dir = spec["input_dir"]
    plan_root = REPO_ROOT / "artifacts" / "support_context_and_l4_generation_plan"
    plan = json.loads((plan_root / scenario / f"{slug}.plan.json").read_text())
    diagnostics = json.loads((plan_root / scenario / f"{slug}.diagnostics.json").read_text())
    document_text = (input_dir / "text.txt").read_text(errors="replace")
    payload = json.loads((input_dir / "payload.json").read_text())
    return generate_normalized_l4_documents(
        generation_plan_artifact=plan,
        generation_diagnostics_artifact=diagnostics,
        document_text=document_text,
        payload=payload,
        output_dir=str(output_root / scenario / spec["output_slug"]),
    )


if __name__ == "__main__":
    raise SystemExit(main())
