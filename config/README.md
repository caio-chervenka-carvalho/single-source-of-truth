# Configuration

`defaults.yaml` contains non-secret local defaults. Runtime-specific values should be supplied
through environment variables using the `SST_` prefix or through a local `.env` file. OpenAI keys
may be supplied as `OPENAI_API_KEY` or `SST_OPENAI_API_KEY`. The shared OpenAI request timeout may
be supplied as `OPENAI_TIMEOUT_SECONDS` or `SST_OPENAI_TIMEOUT_SECONDS`; provider-level retries may
be supplied as `OPENAI_PROVIDER_MAX_RETRIES` or `SST_OPENAI_PROVIDER_MAX_RETRIES`. Secrets must not
be committed here.

Primary/support boundary detection uses the shared OpenAI model setting and adds:

- `SST_ENABLE_AI_PRIMARY_SUPPORT_BOUNDARY_DETECTION`
- `SST_PRIMARY_SUPPORT_BOUNDARY_AI_MAX_RETRIES`
- `SST_PRIMARY_SUPPORT_BOUNDARY_ARTIFACT_ROOT`

Support-context classification and L4 generation planning uses the shared OpenAI model setting and
adds:

- `SST_ENABLE_AI_SUPPORT_CONTEXT_AND_L4_PLANNING`
- `SST_SUPPORT_CONTEXT_AND_L4_PLANNING_AI_MAX_RETRIES`
- `SST_SUPPORT_CONTEXT_AND_L4_PLANNING_ARTIFACT_ROOT`

Normalized L4 generation uses the shared OpenAI model setting and adds:

- `SST_ENABLE_AI_NORMALIZED_L4_GENERATION`
- `SST_NORMALIZED_L4_GENERATION_AI_MAX_RETRIES`
- `SST_NORMALIZED_L4_GENERATION_REPAIR_MAX_RETRIES`
- `SST_NORMALIZED_L4_GENERATION_OPENAI_TIMEOUT_SECONDS`
- `SST_NORMALIZED_L4_GENERATION_ARTIFACT_ROOT`
