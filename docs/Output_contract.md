# Output Contract

## Status

The approved Phase 1 output contracts in this document cover source document role classification,
L4 candidate detection, and the combined primary/supporting process separation plus boundary
detection stage.

Source document role classification lives in
`src/modules/l4_taxonomy/source_document_role_classification/`, with generated JSON Schema in
`schemas/source_document_role_classification.schema.json`. L4 candidate detection lives in
`src/modules/l4_taxonomy/l4_candidate_detection/` and reuses the approved contract in
`src/modules/l4_taxonomy/contracts/l4_candidate_detection.py`, with generated JSON Schema in
`schemas/l4_candidate_detection.schema.json`.

The extraction pipeline remains outside the SST implementation boundary. This contract references
processed extraction source units, pages, images, tables, and text snippets without redefining the
upstream `payload.json` schema.

## Contract package files

The implementation-ready package contains:

- `src/modules/l4_taxonomy/source_document_role_classification/`: implemented hybrid AI source
  role classifier.
- `schemas/source_document_role_classification.schema.json`: generated JSON Schema for source
  role classification outputs.
- `src/modules/l4_taxonomy/l4_candidate_detection/`: implemented candidate-detection stage.
- `src/modules/l4_taxonomy/contracts/l4_candidate_detection.py`: source Pydantic contract.
- `schemas/l4_candidate_detection.schema.json`: generated JSON Schema for external validation.
- `src/modules/l4_taxonomy/primary_support_boundary_detection/`: implemented combined
  primary/supporting process and boundary-detection stage.
- `src/modules/l4_taxonomy/contracts/primary_support_boundary_detection.py`: source Pydantic
  contract for final boundary results.
- `schemas/primary_support_boundary_detection.schema.json`: generated JSON Schema for external
  validation.
- `examples/l4_candidate_detection/*.example.json`: valid illustrative contract examples.
- `gold_outputs/l4_candidate_detection/**/*.expected.json`: draft expected outputs for future
  manually reviewed gold data.
- `tests/modules/l4_taxonomy/unit/test_l4_candidate_detection_contract_models.py`: model
  invariant tests.
- `tests/modules/l4_taxonomy/unit/test_l4_candidate_detection_schema.py`: generated schema tests.
- `tests/modules/l4_taxonomy/integration/test_l4_candidate_detection_examples_validate.py`:
  contract example validation tests.
- `tests/modules/l4_taxonomy/integration/test_l4_candidate_detection_gold_placeholders.py`: draft
  gold placeholder validation tests.
- `tests/modules/l4_taxonomy/integration/test_source_document_role_classification_gold.py`: source
  role classification gold-scenario tests with mocked external AI calls.

`src/modules/l4_taxonomy/models.py` re-exports the candidate-detection contract names for
backward compatibility with the earlier Phase 1 scaffold.

## Source document role classification result

The top-level model is `SourceDocumentRoleClassificationResult` with schema version
`source_document_role_classification.v1`.

Required business fields:

- `schema_version`
- `status`
- `document_id`
- `source_file_name`
- `document_role`
- `confidence`
- `classification_evidence`
- `role_signals`
- `estimated_l4_cardinality`
- `review_flags`
- `metadata`

This stage classifies the whole processed source document before L4 candidate detection. It does
not return actual L4 candidates.

Normalized document-role enum values:

- `single_l4`
- `multi_l4`
- `training_reference`
- `workshop_weak_source`
- `unknown`

`estimated_l4_cardinality` is document-level only and supports:

- `zero`
- `one`
- `multiple`
- `unknown`

The classifier uses deterministic signal extraction plus an approved OpenAI classifier invoked
through LangChain and orchestrated by LangGraph. LLM output must validate against the Pydantic
structured-output contract and additional business validators. Malformed or inconsistent model
outputs trigger one repair/retry attempt, then deterministic fallback.

## Artifact types

Contract examples are illustrative, valid JSON files with `status: contract_example`. They show how
the contract can represent the four representative document types. They are not manually reviewed
truth data and should not be used as final evaluation labels.

Gold expected outputs are manually reviewed expected outputs for evaluation. The files currently
under `gold_outputs/l4_candidate_detection/` are placeholders with
`status: draft_requires_manual_review`. They may be copied from the examples for now, but they must
be reviewed and updated by humans before being promoted to `status: reviewed_gold`.

Implementation outputs emitted by the L4 candidate detection stage use
`status: implementation_output` and validate against the same Pydantic contract and JSON Schema.
Runtime outputs are saved under `artifacts/l4_candidate_detection/`, with diagnostics sidecars for
run metadata that does not belong in the strict output contract.

## L4 candidate detection result

The top-level model is `L4CandidateDetectionResult` with schema version
`l4_candidate_detection.v1`.

Required business fields:

- `schema_version`
- `status`
- `document_id`
- `source_file_name`
- `document_role`
- `detected_candidates`
- `rejected_candidates`
- `non_l4_mentions`
- `global_supporting_processes`
- `review_flags`
- `confidence_summary`
- `traceability_summary`
- `metadata`

The result separates strong or reviewable L4 candidates from rejected candidates and non-L4
mentions. This distinction is important because a source document can contain one clean L4, many
possible L4s, training/reference material, support-only SAP transaction mentions, or insufficient
procedural evidence.

## Candidate model

Each candidate is represented as `L4CandidateDetectionCandidate`.

Core fields:

- `candidate_id`: stable unique identifier within the source document.
- `candidate_title`: human-readable proposed L4 title or rejected mention title.
- `process_name`: business process or action name, when known.
- `candidate_type`: one of `primary_l4_candidate`, `supporting_process`,
  `reference_candidate`, `compound_candidate`, `rejected_candidate`, or `non_l4_mention`.
- `primary_t_code_or_app`: primary SAP transaction, app, report, system, course, or other
  reference when the candidate has one.
- `supporting_t_codes_or_apps`: supporting or mention-only references that must not be promoted
  to primary L4s without evidence.
- `business_domain`: business area such as Record-to-Report, finance, accounting, tax, or
  controllership.
- `source_pages`: pages that support the candidate decision.
- `evidence_spans`: traceable source evidence.
- `evidence_summary`: concise rationale for the candidate decision.
- `procedural_strength`: confidence in executable procedural evidence.
- `confidence`: overall confidence in the candidate decision.
- `should_generate_l4`: whether downstream planning/generation may proceed.
- `generation_priority`: `high`, `medium`, `low`, or `none`.
- `downstream_boundary_hints`: likely page/source ranges for the later boundary stage.
- `missing_information`: details needed before safe L4 generation.
- `review_flags`: standard flags explaining ambiguity or weakness.
- `rejection_reason`: structured rejection reason required for rejected candidates and non-L4
  mentions.

## Evidence model

Each `EvidenceSpan` can reference:

- Page number
- Source unit identifier, if available
- Heading
- Text snippet
- Image id
- Image placeholder
- Image description
- Table reference
- Evidence type
- Confidence

Supported evidence types:

- `heading`
- `text_span`
- `numbered_step`
- `bullet_list`
- `image_placeholder`
- `image_description`
- `table`
- `metadata`
- `page_marker`

Every evidence span must map to at least one source page or source unit reference. The model does
not require the upstream extractor to expose all fields; it allows SST to preserve whatever stable
reference the processed bundle provides.

## Confidence model

Confidence is represented by:

- `score`: optional numeric score from `0.0` to `1.0`
- `label`: `very_high`, `high`, `medium`, `low`, `very_low`, or `unknown`
- `rationale`: optional explanation

Numeric score is optional because some early stages may only have qualitative review judgments.
When a candidate has `should_generate_l4=true`, its procedural strength cannot be `low`,
`very_low`, or `unknown`.

## Review flags

Standard review flag codes:

- `ambiguous_candidate`
- `weak_procedural_evidence`
- `multiple_processes_in_candidate`
- `supporting_tcode_only`
- `insufficient_boundary_evidence`
- `missing_steps`
- `missing_screenshots`
- `mostly_conceptual`
- `mostly_training_material`
- `mostly_image_based`
- `requires_human_review`

Each flag has severity `info`, `warning`, or `error`, plus a message.

## Validation rules

The contract enforces these invariants:

- Candidate IDs must be unique across detected, rejected, and non-L4 records.
- `primary_t_code_or_app` must have role `primary`.
- `supporting_t_codes_or_apps` cannot contain role `primary`.
- `global_supporting_processes` cannot contain role `primary`.
- `non_l4_mention` records must be placed in `non_l4_mentions`.
- `rejected_candidate` records must be placed in `rejected_candidates`.
- Rejected and non-L4 candidates must set `should_generate_l4=false`.
- Rejected and non-L4 candidates must include `rejection_reason`.
- `should_generate_l4=true` requires source pages, evidence spans, a generation priority other
  than `none`, and sufficient procedural strength.
- Non-generatable candidates cannot have `generation_priority=high`.
- Evidence spans must map to a page, source unit, image, placeholder, or table reference.
- Candidate source pages and boundary hint pages must be within `metadata.page_count` when page
  count is available.

Business rules that require interpretation, such as whether a T-code mention is primary or
supporting, are intentionally not implemented here. This contract only records and validates the
decision shape.

## JSON schema structure

The JSON Schema is generated from the Pydantic model with:

```python
L4CandidateDetectionResult.model_json_schema()
```

The generated schema is committed at:

```text
schemas/l4_candidate_detection.schema.json
```

Expected top-level shape:

```json
{
  "schema_version": "l4_candidate_detection.v1",
  "status": "contract_example",
  "document_id": "string",
  "source_file_name": "string",
  "document_role": {},
  "detected_candidates": [],
  "rejected_candidates": [],
  "non_l4_mentions": [],
  "global_supporting_processes": [],
  "review_flags": [],
  "confidence_summary": {},
  "traceability_summary": {},
  "metadata": {}
}
```

## Representative examples

Complete example files are stored under `examples/l4_candidate_detection/`. The snippets below are
abbreviated for readability; use the JSON files as the validation fixtures.

### Single L4: CFIN ZFIN60 job aid

Expected result:

- One `primary_l4_candidate`
- Candidate title: `Execute Business Validation Report ZFIN60`
- Primary report/app: `ZFIN60`
- `should_generate_l4=true`
- `generation_priority=high`
- Strong evidence from purpose, business condition, app name, CFIN roles, numbered execution steps,
  report-field guidance, screenshots, and spreadsheet/table evidence.

Example candidate summary:

```json
{
  "candidate_id": "cfin-zfin60-business-validation-report",
  "candidate_title": "Execute Business Validation Report ZFIN60",
  "candidate_type": "primary_l4_candidate",
  "primary_t_code_or_app": {
    "name": "ZFIN60",
    "reference_type": "report",
    "role": "primary"
  },
  "source_pages": [2, 3, 4, 5, 6],
  "should_generate_l4": true,
  "generation_priority": "high"
}
```

### Multi-L4: clearing job aids

Expected result:

- Candidate: automatic clearing with `F.13`
- Candidate: manual G/L clearing with `F-03`
- Candidate: assignment/document field correction with `FB02`
- Candidate: charge-off/write-off handling during clearing
- Supporting or mention-only references such as `FAGLL03` and `FBB1` unless the evidence supports
  a standalone procedural scope.

Important rule: do not create one L4 for every T-code mention. Each generated L4 requires a primary
action, source evidence, enough procedural detail, and boundary hints.

Example charge-off/write-off candidate:

```json
{
  "candidate_id": "clearing-charge-off-write-off-difference",
  "candidate_title": "Charge Off or Write Off Clearing Differences",
  "candidate_type": "primary_l4_candidate",
  "primary_t_code_or_app": {
    "name": "F-03",
    "reference_type": "t_code",
    "role": "primary"
  },
  "supporting_t_codes_or_apps": [],
  "source_pages": [18, 19, 20, 21, 22],
  "should_generate_l4": true,
  "generation_priority": "medium"
}
```

### Training/reference: A100 slide deck

Expected result:

- Document role indicates training/reference material.
- Potential `reference_candidate` records may be captured for A100 account usage and A100
  reconciliation responsibilities.
- `should_generate_l4=false` unless future review finds complete executable steps.
- Review flags include `mostly_training_material`, `missing_steps`, and
  `requires_human_review`.

Example candidate summary:

```json
{
  "candidate_id": "a100-reconciliation-responsibilities-reference",
  "candidate_title": "A100 Reconciliation Responsibilities",
  "candidate_type": "reference_candidate",
  "source_pages": [34, 35, 36],
  "should_generate_l4": false,
  "generation_priority": "low",
  "missing_information": ["Executable step sequence", "System screens", "Primary application"]
}
```

### Workshop/weak source: BSR Control 2 and CRP process

Expected result:

- Zero strong L4 candidates, or only rejected/low-confidence records.
- Review flags include `mostly_conceptual`, `mostly_image_based`, `missing_steps`,
  `weak_procedural_evidence`, and `requires_human_review`.
- The result should not pretend conceptual workshop material is a complete procedural job aid.

Example rejected candidate summary:

```json
{
  "candidate_id": "bsr-crp-process-overview",
  "candidate_title": "BSR Control 2 and CRP Process Overview",
  "candidate_type": "rejected_candidate",
  "source_pages": [1, 5, 6, 9],
  "should_generate_l4": false,
  "generation_priority": "none",
  "rejection_reason": "Source contains conceptual workshop content without executable steps."
}
```

## Downstream usage

Boundary detection should consume `source_pages`, `evidence_spans`, and
`downstream_boundary_hints`. Support-context classification should consume supporting system
references, non-L4 mentions, and review flags. L4 planning and generation should consume only
candidates with `should_generate_l4=true`, sufficient procedural strength, and traceable evidence.

## Primary/supporting process and boundary detection result

The top-level model is `PrimarySupportBoundaryResult` with schema version
`primary_support_boundary_detection.v1`.

Required business fields:

- `schema_version`
- `status`
- `resolution_status`
- `document_id`
- `source_file_name`
- `document_role`
- `upstream_artifacts`
- `candidate_resolutions`
- `process_relationships`
- `page_assignments`
- `unassigned_pages`
- `global_review_flags`
- `confidence_summary`
- `traceability_summary`
- `metadata`
- `diagnostics`

This stage consumes the role-classification artifact, candidate artifact, candidate diagnostics,
processed `text.txt`, and processed `payload.json`. It does not rerun upstream stages and does not
generate final L4 content.

Candidate resolutions use statuses:

- `confirmed`
- `downgraded`
- `merged`
- `split`
- `rejected`
- `requires_review`

Process/reference roles include:

- `primary_process`
- `supporting_process`
- `prerequisite_process`
- `validation_process`
- `investigation_process`
- `navigation_reference`
- `post_process`
- `alternative_process`
- `shared_context`
- `unrelated_process`
- `rejected_reference`

Page ownership uses:

- `candidate_core`
- `candidate_support`
- `shared_support`
- `transition`
- `noise`
- `unrelated`
- `unresolved`

Boundary ranges support non-contiguous page ownership through `core`, `support`, `shared`,
`excluded`, `transition`, and `unresolved` range types. Image IDs, image placeholders, table IDs,
source-unit IDs, and evidence IDs are preserved on ranges and page assignments.

Runtime outputs are saved under:

```text
artifacts/primary_support_boundary_detection/<scenario>/
```

Each scenario has a `.boundaries.json` result and `.diagnostics.json` sidecar.

## Support-context classification and L4 generation-plan result

The top-level model is `SupportContextAndL4PlanResult` with schema version
`support_context_and_l4_generation_plan.v1`.

This combined stage consumes the completed primary/support boundary artifact, boundary diagnostics,
processed `text.txt`, and processed `payload.json`. It does not rerun upstream stages and does not
generate final normalized L4 prose. Its public entry point is:

```python
build_support_context_and_l4_plans(
    boundary_artifact: Mapping[str, Any],
    boundary_diagnostics_artifact: Mapping[str, Any],
    document_text: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]
```

The public function returns `result.model_dump(mode="json")`; external callers do not instantiate a
service class.

Required business fields:

- `schema_version`
- `status`
- `planning_status`
- `document_id`
- `source_file_name`
- `document_role`
- `upstream_artifacts`
- `candidate_contexts`
- `generation_plans`
- `excluded_content`
- `shared_context_registry`
- `global_review_flags`
- `confidence_summary`
- `traceability_summary`
- `metadata`
- `diagnostics`

Candidate-level planning statuses include:

- `ready_for_generation`
- `partial`
- `requires_review`
- `insufficient_source`
- `no_plan`

Support-context blocks classify source content as purpose, business context, prerequisite,
dependency, role/responsibility, core instruction, input requirement, decision rule, warning,
caution, note, validation, expected result, troubleshooting, exception, alternative path, example,
definition, reference, appendix, shared context, transition context, unrelated, noise, or
insufficient evidence. Each block also declares intended downstream usage, such as include as
section, include inside step, include as validation, include as troubleshooting, reuse across
candidates, exclude, or requires review.

The plan contract includes section sequence, procedure outline, image placements, table placements,
shared-content usage, excluded content, missing information, and source traceability. It is an
executable planning artifact for the future normalized L4 JSON stage; it is not final L4 prose.

Runtime outputs are saved by the separate scenario runner under:

```text
artifacts/support_context_and_l4_generation_plan/<scenario>/
```

Each scenario has a `.plan.json` result and `.diagnostics.json` sidecar. The public API does not
persist artifacts by itself.

## Normalized L4 generation result

The normalized L4 generation stage lives in
`src/modules/l4_taxonomy/normalized_l4_generation/`. It consumes the support-context and L4
generation-plan artifact, its diagnostics sidecar, processed `text.txt`, and processed
`payload.json`. It does not rerun upstream classification, candidate detection, boundary detection,
support-context classification, or planning.

Its public entry point is:

```python
generate_normalized_l4_documents(
    generation_plan_artifact: dict,
    generation_diagnostics_artifact: dict,
    document_text: str,
    payload: dict,
    output_dir: str,
) -> dict
```

The public function returns `manifest.model_dump(mode="json")`; external callers do not instantiate
a service, graph, generator, or validator class.

The final Word-ready document model is `NormalizedL4Document` with schema version
`normalized_l4.v1`, defined in
`src/modules/l4_taxonomy/contracts/normalized_l4_generation.py`, with generated JSON Schema in
`schemas/normalized_l4_generation.schema.json`.

Required business fields:

- `schema_version`
- `l4_document_id`
- `candidate_id`
- `generation_plan_id`
- `source_document_id`
- `source_file_name`
- `document_status`
- `l4_title`
- `support_information`
- `l4_information`
- `traceability`
- `quality_validation`
- `review_flags`
- `metadata`

Each normalized L4 document represents exactly one approved candidate. For `single_l4` and
`multi_l4` source roles, that candidate is one operational action. Multi-L4 sources therefore
produce multiple independent `.normalized_l4.json` files. Rejected, support-only, and no-plan
candidates do not receive normalized L4 files and are recorded as `skipped_candidates` when they are
intentionally outside this stage's generation scope.

For `training_reference` sources, an `insufficient_source` plan may still produce a bounded
reference-guide file when it has usable context blocks and a planned section sequence. These outputs
do not invent executable transaction steps; they are emitted as `ready_with_warnings` with a human
review flag so they can be handled differently before DOCX publication.

`support_information` is the exclusive home for introduction/purpose, subprocess concepts,
exceptions and troubleshooting, and appendix/reference prose. `l4_information.normalized_text`
contains only the executable L4 instructional body for the approved operational action. It may use
Markdown headings for the L4 title and procedure structure, but it must not duplicate support
sections such as Purpose, Concepts, Exceptions, Troubleshooting, Appendix, References, or Support
Information. Only step-targeted operational images are placed in the L4 body; support/reference
visuals remain source evidence and do not force appendix placeholders into `normalized_text`.
All user-facing prose must read as a standalone guide and must not reference source documents,
provided evidence, page excerpts, or what the source did or did not say. Traceability remains in the
structured JSON fields, not in the guide wording.

Document statuses are:

- `ready_for_docx`
- `ready_with_warnings`
- `requires_review`
- `blocked`

The top-level manifest model is `NormalizedL4GenerationManifest` with schema version
`normalized_l4_generation_manifest.v1`. It records generated output paths, blocked candidates,
skipped candidates, review flags, diagnostics path, and manifest path. `blocked_candidates` means
the stage attempted or should have attempted generation but could not produce a usable file.
`skipped_candidates` means the upstream candidate is intentionally not a normalized-L4 output, such
as support-only/no-plan material.

Runtime outputs are saved under caller-provided output directories. The scenario runner writes to:

```text
artifacts/normalized_l4_generation/<scenario>/<source_slug>/
```

Each run writes:

- one `*.normalized_l4.json` file per generated L4
- `manifest.json`
- `diagnostics.json`

AI content generation is mandatory for eligible candidates. If OpenAI generation cannot execute or
validated output cannot be produced after bounded retry and repair, the candidate is blocked in the
manifest instead of receiving a deterministic substitute.

## DOCX template rendering Phase 2 result

The deterministic DOCX rendering stage lives in
`src/modules/l4_taxonomy/docx_template_rendering/` and exposes:

```python
def render_l4_text_documents(
    input_artifact_dir: str,
    output_artifact_dir: str,
    template_path: str | None = None,
) -> dict
```

The public function returns `result.model_dump(mode="json")`. It consumes one normalized-L4 source
artifact folder, discovers every `*.normalized_l4.json` file in that folder, copies the approved
template at `src/modules/l4_taxonomy/template/level_4_taxonomy_template.docx`, and generates one
DOCX per normalized L4 document. If no normalized L4 JSON exists, it uses
`src/modules/l4_taxonomy/template/failed_level_4_taxonomy_template.docx` to create one failure DOCX
from the upstream manifest and diagnostics.

Successful L4 documents replace these exact, case-sensitive business placeholders:

- `{{l4_title}}`
- `{{introduction_purpose}}`
- `{{sub_process_general_concepts}}`
- `{{l4_normalized_text}}`
- `{{exceptions_and_troubleshooting}}`
- `{{Appendix}}`

The `{{l4_title}}` placeholder is populated from `NormalizedL4Document.l4_title`, preserving the
template heading formatting. The first Markdown heading in `l4_information.normalized_text` is
suppressed only when it matches `l4_title`, preventing duplicate visible titles.

Image placeholders such as `{{image_025}}` are resolved from
`l4_information.images[*].placeholder` and `l4_information.images[*].path`. When the source image
file can be opened, the placeholder is replaced by an inline image at the same position; aspect
ratio is preserved and width is capped to the printable page width. Missing or corrupt images are
recorded in warnings, rendering continues, and the placeholder remains visible.

Failure documents replace these exact placeholders in the failure template:

- `{{introduction_purpose}}`
- `{{failure_reason}}`
- `{{sub_process_general_concepts}}`

Failure content is built deterministically from the upstream manifest and diagnostics whenever
those artifacts contain sufficient context. A grounded OpenAI fallback may be used only when that
deterministic evidence is insufficient; it must not invent procedural steps.

Runtime outputs are saved under caller-provided output directories. The recommended scenario path
is:

```text
artifacts/docx_template_rendering/<scenario>/<source_slug>/
```

Each run writes generated DOCX files, `manifest.json`, and `diagnostics.json`. Temporary page PNGs
created for render-smoke QA are written outside the artifact tree and are not business outputs.
