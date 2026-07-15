# AI Engineering Guidelines

## Required workflow

All engineering work follows this sequence:

1. Analyze the requested change and existing project context.
2. Propose the design, contracts, assumptions, and risks.
3. Wait for explicit approval.
4. Implement only the approved scope.

Do not use implementation as a substitute for architecture discussion.

## Engineering principles

- Treat SST as an enterprise knowledge-normalization platform.
- Keep the completed extraction pipeline outside the SST implementation boundary.
- Keep every module independent and located under `src/modules/<module_name>/`.
- Keep module orchestration in that module's `main.py`.
- Keep full-pipeline orchestration in `src/main.py`.
- Prefer direct, readable Python over framework abstractions.
- Preserve source evidence and document provenance in future stage outputs.
- Never silently force an AI decision when evidence is missing or ambiguous.
- Keep secrets, credentials, and enterprise content out of source control.

## Coding standards

- Use Python 3.12 and Pydantic 2.
- Format and lint with Ruff.
- Test with pytest.
- Add type annotations to public functions and models.
- Keep files focused on the responsibility named by the file.
- Avoid hidden global state and module-level side effects.
- Use explicit names that reflect business terminology.
- Do not add dependencies without documenting the reason.

## AI agent responsibilities

Before modifying a module, an AI engineer must:

- Read its documentation and existing models.
- Confirm its input and output boundaries.
- Identify incomplete or assumed business definitions.
- Avoid changing another module unless that change is part of the approved plan.
- Update documentation when a contract or architectural decision changes.
- Report verification results and unresolved risks after implementation.

## Current restrictions

Source document role classification has been separately approved for Phase 1 and may use OpenAI,
LangChain, LangGraph, prompts, structured model output, validation, retry, and deterministic
fallback behavior.

Until each remaining Phase 1 stage is separately approved, do not implement candidate detection,
boundary detection, similarity, generation, rendering behavior, or additional agentic behavior
outside the approved source document role classification scope.
