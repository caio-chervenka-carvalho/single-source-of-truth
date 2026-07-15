# Evaluation

## Status

Source document role classification, L4 candidate detection, and combined primary/supporting
process plus boundary detection now have automated scenario tests for the four approved
representative bundles. Candidate and boundary tests compare structured business decisions rather
than exact prose, including candidate counts, candidate IDs, primary references, generation
decisions, priorities, page hints, final page ownership, overlap/transition handling, review flags,
and rejection reasons. Broader evaluation metrics remain deferred until more reviewed examples,
accepted L4 outputs, and business definitions are available.

Support-context classification and L4 generation planning now has automated scenario tests for the
same four representative bundles. The tests validate public API shape, schema compliance, AI
retry/fallback behavior with mocked planners, single-L4 planning, multi-L4 independent plans,
shared and transition page reconciliation, image/table placement, training/reference
insufficient-source handling, and weak-source no-plan behavior.

Normalized L4 generation now has automated unit and integration tests over the same four
representative bundles. The tests validate the public manifest API, schema compliance, one-file-per
approved-candidate persistence, multi-L4 independent output counts, no-output behavior for
insufficient and weak sources, retry exhaustion, validation repair, image placeholder/registry
consistency, traceability presence, and gated real OpenAI execution.

## Evaluation areas to define

- Document-role classification quality
- L4 candidate precision and recall
- Boundary accuracy
- Primary versus supporting process accuracy
- Support-context accuracy
- Instruction completeness and factual grounding
- Traceability coverage
- Structural validity of generated L4 documents
- Human reviewer acceptance and correction effort

## Required evaluation material

Before AI implementation, the project needs a sanitized and versioned evaluation set containing
source bundles, expected decisions, expected boundaries, expected L4 outputs where applicable, and
clear annotation guidance. Evaluation data must not contain unapproved enterprise content.

Metric definitions, acceptance thresholds, and reviewer workflow remain open decisions.
