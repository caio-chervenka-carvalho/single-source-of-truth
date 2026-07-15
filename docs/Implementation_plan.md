# Implementation Plan

## Phase 0 — Project setup

### Completed foundation

- Establish a Python 3.12 project with Pydantic 2, pytest, and Ruff.
- Document the architecture, workflow, known extraction boundary, and roadmap.
- Create the root pipeline placeholder.
- Create the independent `l4_taxonomy` module structure.
- Define initial module-owned Pydantic models without processing behavior.
- Create empty pytest folders for future unit and integration tests.

### Input contract follow-up

The exact extraction schema is not currently available. `Input_contract.md` records only the
known frozen boundary. It will be populated with exact fields and sanitized examples while the L4
module is designed. The upstream format will be documented, not redesigned.

## Phase 1 — L4 intelligence pipeline

Each remaining item requires its own analysis, contract proposal, approval, implementation, and
tests:

1. Document role classification — implemented with deterministic signals, OpenAI via LangChain
   structured output, LangGraph orchestration, Pydantic validation, one repair/retry attempt, and
   deterministic fallback.
2. L4 candidate detection — implemented with deterministic page/system/procedural signals,
   optional OpenAI via LangChain structured output, bounded retry/repair, contract validation,
   deterministic fallback, artifact writing, and gold-scenario tests.
3. Primary versus supporting process separation — implemented as a combined stage with boundary
   detection under `src/modules/l4_taxonomy/primary_support_boundary_detection/`.
4. Boundary detection — implemented as part of the combined primary/support boundary stage.
5. Support context classification — implemented as a combined stage with L4 generation planning
   under `src/modules/l4_taxonomy/support_context_and_l4_generation_plan/`.
6. L4 planning — implemented as part of the combined support-context and generation-plan stage.
7. L4 generation — implemented as the normalized L4 generation stage under
   `src/modules/l4_taxonomy/normalized_l4_generation/`.
8. Traceability — implemented inside normalized L4 generation at section, instruction, image, and
   validation/warning levels.
9. Validation — implemented inside normalized L4 generation for completeness, groundedness,
   procedure integrity, and image placement.
10. DOCX rendering

OpenAI, LangChain, LangGraph, and Pinecone are approved Phase 1 AI technologies. Pinecone remains
deferred until a retrieval-backed stage needs reviewed examples or semantic search.

## Future phases

Topic similarity, knowledge clustering, L3 generation, and L2 taxonomy work are out of scope for
the current bootstrap and Phase 1 implementation.
