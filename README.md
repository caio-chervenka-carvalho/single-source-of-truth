# Single Source of Truth

Single Source of Truth (SST) is an enterprise AI document intelligence platform for normalizing
heterogeneous SharePoint content into a hierarchical knowledge base:

- L2 taxonomies
- L3 process documents
- L4 job aids

The objective is enterprise knowledge normalization, not general-purpose document rewriting.

## Current status

The upstream extraction pipeline is a completed dependency. It processes DOCX, PPTX, and PDF
documents and produces a `Processed/` bundle containing extracted text, images, and metadata.
SST begins after that extraction boundary.

Phase 0 provides the project structure, documentation, configuration, Pydantic models, and test
scaffolding. Phase 1 source document role classification is implemented as a hybrid deterministic
and AI stage using OpenAI through LangChain, with LangGraph orchestration and Pydantic validation.
Phase 1 L4 candidate detection is implemented as a deterministic-signal and optional structured-AI
stage that consumes saved role-classification artifacts and emits the approved candidate-detection
contract. Primary versus supporting process separation and L4 boundary detection are implemented as
a combined downstream stage that consumes role-classification, candidate, diagnostics, text, and
payload artifacts; resolves candidate relationships and page ownership; and emits a validated
boundary contract. Support-context classification and L4 generation planning are implemented as a
combined downstream stage that consumes boundary artifacts, source text, and payload metadata; it
classifies candidate support context, reconciles shared/transition content, and emits traceable
generation plans without writing final L4 prose. Normalized L4 generation is implemented as the
first final-content stage: it consumes generation plans, source text, and payload metadata; uses
OpenAI through LangChain with LangGraph orchestration; generates one independent normalized L4 JSON
file per approved candidate; emits review-ready reference guides for eligible training-reference
plans; validates completeness, groundedness, procedure integrity, and image placement; and writes a
manifest plus diagnostics. DOCX template rendering Phase 2 consumes normalized L4 JSON artifacts,
copies the approved Word templates, replaces the approved text placeholders, inserts registered L4
images when source image files are available, and emits DOCX outputs plus manifest and diagnostics
artifacts.

## Architecture

The repository uses independent modules under `src/modules/`. Each module owns its models,
processing files, and local orchestration entry point. The root `src/main.py` will eventually
orchestrate the complete SST pipeline.

The first module is `l4_taxonomy`. Its future stages are:

1. Document role classification
2. L4 candidate detection
3. Primary versus supporting process separation
4. Boundary detection
5. Support context classification
6. L4 planning
7. L4 generation
8. Traceability
9. Validation
10. DOCX rendering

See [docs/Architecture.md](docs/Architecture.md) for the full boundary and responsibility model.

## Roadmap

- Phase 0: project bootstrap and frozen input-contract documentation
- Phase 1: L4 intelligence pipeline
- Future: topic similarity, knowledge clustering, and L3 generation

Future phases are not part of the current implementation scope.

## Development setup

Python 3.12 is required. With `uv` installed:

```bash
uv sync --dev
uv run ruff check .
```

Equivalent standard Python tooling may be used by creating a virtual environment and installing
the dependencies declared in `pyproject.toml`.

The root application entry point is still a placeholder. The source document role classification
stage exposes `classify_source_document_role` from
`src/modules/l4_taxonomy/source_document_role_classification/main.py`. The L4 candidate detection
stage exposes `detect_l4_candidates` from
`src/modules/l4_taxonomy/l4_candidate_detection/main.py`. The combined primary/supporting process
and boundary stage exposes `resolve_primary_support_and_boundaries` from
`src/modules/l4_taxonomy/primary_support_boundary_detection/main.py`. The combined support-context
and L4 generation-plan stage exposes `build_support_context_and_l4_plans` from
`src/modules/l4_taxonomy/support_context_and_l4_generation_plan/main.py`. The normalized L4
generation stage exposes `generate_normalized_l4_documents` from
`src/modules/l4_taxonomy/normalized_l4_generation/main.py`. The deterministic DOCX template
rendering stage exposes `render_l4_text_documents` from
`src/modules/l4_taxonomy/docx_template_rendering/main.py`.

`python-docx` is used for deterministic DOCX/OOXML template editing and image insertion.
`pypdfium2` and `Pillow` are used for image sizing and temporary render-smoke PNG generation after
LibreOffice converts generated DOCX files to PDF; QA PNGs are not business artifacts.
# single-source-of-truth
