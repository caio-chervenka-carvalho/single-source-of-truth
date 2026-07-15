# Architecture

## Objective

SST consumes already-extracted enterprise documents and progressively normalizes their knowledge
into L2 taxonomies, L3 process documents, and L4 job aids. The current scope establishes the
foundation for the L4 pipeline only.

## System boundary

The existing extraction pipeline is upstream and is not owned by SST. It supports DOCX, PPTX, and
PDF and produces a `Processed/` directory with:

```text
Processed/
├── images/
│   ├── image_001.png
│   └── image_002.png
├── text.txt
└── payload.json
```

SST consumes this bundle. It must not alter the extracted files or redefine their contract.

## Repository architecture

The codebase uses independent module folders:

```text
src/main.py                         Complete SST pipeline entry point
src/modules/<module_name>/main.py   Module pipeline entry point
src/modules/<module_name>/models.py Module-owned data models
src/modules/<module_name>/*.py      Module processing stages
```

There is no shared pipeline framework. Modules exchange explicit Pydantic models and remain
responsible for their own processing sequence.

## L4 taxonomy module

`src/modules/l4_taxonomy/` owns the complete future L4 taxonomy pipeline. Its planned processing
order follows the current roadmap:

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

The ordering between process separation and boundary detection should be reassessed when real
extraction samples and business examples are available. This is an open design question, not a
bootstrap change.

## Responsibilities

The root pipeline will eventually select and invoke modules. It must not contain the internal
business logic of those modules.

The L4 taxonomy module will own its models, stage implementations, local sequencing, and output.
Configuration and base exceptions remain small repository-level concerns.

## Dependencies

Current runtime dependencies include Pydantic, pydantic-settings, LangChain, LangGraph,
langchain-openai, and python-dotenv. OpenAI is the approved AI provider for Phase 1 source document
role classification. LangChain is used for structured model output and LangGraph is used for local
stage orchestration, validation, retry, and deterministic fallback. Pinecone is approved for future
retrieval use but is not required by the current role-classification module.

## Current assumptions

- Extraction completes before SST begins.
- The extraction bundle is read-only from SST's perspective.
- The exact `payload.json` schema is not yet available.
- Phase 1 initially operates on one extracted bundle at a time.
- Source document role classification is implemented under
  `src/modules/l4_taxonomy/source_document_role_classification/`.
- L4 candidate detection is implemented under
  `src/modules/l4_taxonomy/l4_candidate_detection/`.
- Primary versus supporting process separation and boundary detection are implemented as one
  combined stage under `src/modules/l4_taxonomy/primary_support_boundary_detection/`. The combined
  stage keeps final L4 generation outside its boundary; it resolves candidate actions,
  primary/supporting relationships, final page/source-unit ownership, overlaps, transitions, and
  review-required cases.
- Future top-level modules will be added as sibling folders under `src/modules/`.
