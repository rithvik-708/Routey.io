# ROUTY — Phase 1: Production-Ready Multi-Provider Inference Gateway

## Project Context

You are working on **Routy**, an intelligent LLM inference optimization and routing platform.

Routy aims to help AI application developers reduce inference costs, optimize latency, and maintain response quality by intelligently selecting the most appropriate LLM for each incoming request.

The long-term core technology is **Fused MF + FLARE (Low-Rank Query–Model Interaction for Length-Aware, Resource-Efficient Multi-LLM Routing)**.

The research implementation already contains components for:

- Query and model interaction modelling.
- Low-rank matrix-factorisation-based representations.
- Correctness probability prediction.
- Output token-length prediction.
- Model profiling and telemetry.
- Routing-related inference functionality.
- FastAPI-based inference infrastructure.
- A Next.js monitoring dashboard.

**IMPORTANT:** This phase is about building the foundational inference gateway. Do not prematurely implement or rewrite the Fused MF + FLARE routing algorithm. The gateway must be architected to integrate with it cleanly in Phase 2.

Your task is to transform the existing codebase into the first usable component of Routy.

---

# 1. Primary Objective

Build a production-oriented, OpenAI-compatible LLM inference gateway that provides a unified interface to multiple LLM providers.

A developer should be able to replace their existing OpenAI API base URL with Routy's endpoint and continue using familiar API request formats.

Routy should initially support:

1. OpenAI
2. NVIDIA NIM
3. Google Gemini
4. Anthropic
5. Groq
6. OpenAI-compatible custom endpoints

The architecture must make adding new providers straightforward.

The gateway should handle:

- Request validation.
- Provider abstraction.
- Model registration.
- Provider authentication.
- Request forwarding.
- Response normalization.
- Streaming responses.
- Retries.
- Fallback models.
- Timeouts.
- Usage and cost telemetry.
- Request tracing.
- Error handling.

The system should be modular and designed for future intelligent routing.

---

# 2. Repository Inspection — Mandatory First Step

Before writing any code:

1. Inspect the entire repository structure.
2. Read the existing README and project documentation.
3. Inspect the existing FastAPI application and API routes.
4. Understand the current LLM inference implementation.
5. Identify existing provider integrations.
6. Inspect configuration management and environment variables.
7. Inspect telemetry and profiling implementations.
8. Inspect the existing Next.js dashboard and its API integration.
9. Identify reusable components.
10. Identify architectural conflicts between the existing research implementation and the proposed gateway.

Do not blindly replace existing implementations.

Preserve the research implementation, existing experimental functionality, trained models, evaluation pipelines, and datasets.

Produce a concise implementation plan before making changes.

If an existing component already implements a requirement correctly, extend or reuse it instead of duplicating it.

---

# 3. System Architecture

Implement the gateway using a modular architecture.

The intended logical structure is:

```text
                    ROUTY CLIENT
                         |
                         |
                 OpenAI-Compatible API
                         |
                         v
                  REQUEST VALIDATOR
                         |
                         v
                  REQUEST CONTEXT
                         |
                         v
                  MODEL REGISTRY
                         |
                         v
                 PROVIDER ABSTRACTION
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
          OpenAI      NVIDIA NIM   Gemini
             |           |           |
             v           v           v
          Anthropic    Groq       Custom API
             |           |           |
             +-----------+-----------+
                         |
                         v
                  RESPONSE NORMALIZER
                         |
                         v
                  TELEMETRY ENGINE
                         |
                         v
                   CLIENT RESPONSE
```

This represents the Phase 1 execution flow.

Introduce a routing abstraction between request validation and provider execution, even if Phase 1 only uses static model selection.

This abstraction will later be replaced or extended by the Fused MF + FLARE routing engine.

Do not couple the gateway directly to any specific provider.

---

# 4. Provider Abstraction Layer

Create a provider interface that every LLM integration must implement.

For example:

```python
class BaseLLMProvider:

    async def generate(self, request):
        raise NotImplementedError

    async def generate_stream(self, request):
        raise NotImplementedError

    async def health_check(self):
        raise NotImplementedError

    def get_provider_name(self):
        raise NotImplementedError
```

Adapt this interface to the existing project's conventions.

Each provider implementation should handle:

- Authentication.
- Provider-specific request formatting.
- Provider-specific response parsing.
- Streaming response conversion.
- Provider error normalization.
- Usage extraction.
- Timeout handling.

Implement separate provider modules.

Suggested structure:

```text
app/
├── gateway/
│   ├── routes/
│   │   ├── chat.py
│   │   ├── models.py
│   │   └── health.py
│   │
│   ├── core/
│   │   ├── request_context.py
│   │   ├── request_validator.py
│   │   ├── response_normalizer.py
│   │   └── exceptions.py
│   │
│   ├── providers/
│   │   ├── base.py
│   │   ├── openai.py
│   │   ├── nvidia_nim.py
│   │   ├── gemini.py
│   │   ├── anthropic.py
│   │   ├── groq.py
│   │   ├── openai_compatible.py
│   │   └── registry.py
│   │
│   ├── models/
│   │   ├── registry.py
│   │   └── schemas.py
│   │
│   ├── routing/
│   │   ├── base.py
│   │   └── static_router.py
│   │
│   ├── resilience/
│   │   ├── retry.py
│   │   ├── fallback.py
│   │   └── timeout.py
│   │
│   └── telemetry/
│       ├── collector.py
│       ├── usage.py
│       └── cost.py
```

This is a proposed logical structure. Adapt it to the actual repository instead of creating unnecessary duplicate modules.

---

# 5. OpenAI-Compatible API

Implement the following endpoints.

## POST /v1/chat/completions

This is the primary inference endpoint.

It should accept familiar OpenAI-compatible request payloads.

Example:

```json
{
  "model": "nvidia/llama-3.3-70b",
  "messages": [
    {
      "role": "user",
      "content": "Explain transformer attention mechanisms."
    }
  ],
  "temperature": 0.7,
  "max_tokens": 1000,
  "stream": false
}
```

Requirements:

- Validate the request.
- Resolve the requested model.
- Select the corresponding provider.
- Forward the request.
- Normalize the response.
- Collect usage information.
- Record latency.
- Return an OpenAI-compatible response.

Preserve supported OpenAI fields and reject or clearly report unsupported parameters rather than silently pretending to support them.

## POST /v1/completions

Provide compatibility for legacy completion requests where supported by the configured provider.

## GET /v1/models

Return the models registered in Routy.

Example:

```json
{
  "object": "list",
  "data": [
    {
      "id": "nvidia/llama-3.3-70b",
      "object": "model",
      "owned_by": "nvidia"
    }
  ]
}
```

Only return models that are configured and available.

## GET /health

Return gateway health.

## GET /ready

Return whether the application is ready to accept requests.

## GET /admin/providers

Return configured provider metadata without exposing API keys or secrets.

## GET /admin/telemetry/summary

Return aggregated request statistics.

Protect administrative endpoints with appropriate authentication.

---

# 6. Model Registry

Implement a centralized model registry.

A model should contain metadata such as:

```json
{
  "id": "nvidia/llama-3.3-70b",
  "provider": "nvidia_nim",
  "provider_model_id": "meta/llama-3.3-70b-instruct",
  "enabled": true,
  "capabilities": {
    "chat": true,
    "streaming": true,
    "tools": false,
    "vision": false
  },
  "pricing": {
    "input_per_1m_tokens": null,
    "output_per_1m_tokens": null
  },
  "metadata": {
    "context_window": null,
    "max_output_tokens": null
  }
}
```

Requirements:

- Models must be dynamically registerable.
- Provider-specific identifiers must remain separate from Routy model IDs.
- Support model enable/disable operations.
- Support multiple models from one provider.
- Validate provider/model compatibility.
- Keep pricing configurable.
- Never hardcode model pricing into application logic.

Pricing must be versionable or timestamped so historical telemetry can be interpreted correctly when provider prices change.

Do not invent pricing information.

---

# 7. Static Routing Abstraction

Implement a simple static router for Phase 1.

Its purpose is to establish the interface required by Phase 2.

For example:

```python
class BaseRouter:

    async def select_model(self, request_context):
        raise NotImplementedError
```

Implement:

```python
class StaticRouter(BaseRouter):

    async def select_model(self, request_context):
        # Resolve the explicitly requested model.
        # Validate that the model is enabled.
        # Return its registry configuration.
        pass
```

The static router should:

- Respect explicitly requested models.
- Validate model availability.
- Resolve aliases if configured.
- Return a structured routing decision.
- Record the reason for selection.

Design the interface so that a future intelligent router can use:

- Query embeddings.
- Model representations.
- Correctness probability.
- Expected output token length.
- Cost estimates.
- Latency estimates.
- Customer-specific policies.

Do not implement the actual Fused MF + FLARE model in this phase.

---

# 8. Retry, Fallback and Resilience

Implement robust request execution.

## Retry mechanism

Support:

- Configurable maximum retry attempts.
- Exponential backoff.
- Jitter.
- Retryable versus non-retryable errors.
- Respecting provider Retry-After headers where available.

Do not retry invalid requests or authentication failures unnecessarily.

## Fallback mechanism

Allow users to configure fallback models.

Example:

```yaml
models:
  primary: nvidia/llama-3.3-70b

  fallbacks:
    - openai/gpt-4.1-mini
    - groq/llama-3.3-70b
```

If the primary provider fails due to an eligible transient failure, Routy should attempt the configured fallback.

Requirements:

- Avoid infinite fallback loops.
- Prevent retry storms.
- Maintain an execution trace.
- Record which model ultimately handled the request.
- Respect request deadlines.
- Do not silently fallback on malformed requests or authentication failures.

Fallback behaviour must be configurable.

---

# 9. Streaming Support

Implement Server-Sent Events (SSE) for streaming chat completions.

When the client sends:

```json
{
  "model": "nvidia/llama-3.3-70b",
  "messages": [
    {
      "role": "user",
      "content": "Write a Python web scraper."
    }
  ],
  "stream": true
}
```

Routy should return a compatible stream.

Requirements:

- Stream tokens as they arrive.
- Normalize provider-specific streaming chunks.
- Preserve OpenAI-compatible chunk structures.
- Handle client disconnections.
- Handle provider stream failures.
- Close provider connections correctly.
- Record stream duration and token usage where available.

Do not buffer the entire response before returning it.

Document any provider-specific streaming limitations.

---

# 10. Telemetry and Usage Collection

Telemetry is a foundational component of Routy.

Every inference request should produce a structured execution record.

Capture:

```json
{
  "request_id": "uuid",
  "timestamp": "ISO-8601",
  "requested_model": "nvidia/llama-3.3-70b",
  "selected_model": "nvidia/llama-3.3-70b",
  "provider": "nvidia_nim",
  "input_tokens": 150,
  "output_tokens": 400,
  "total_tokens": 550,
  "estimated_cost": null,
  "latency_ms": 1240,
  "time_to_first_token_ms": null,
  "streaming": false,
  "retry_count": 0,
  "fallback_used": false,
  "status": "success"
}
```

The schema is illustrative. Adapt it to the actual available information.

Collect:

- Request count.
- Successful requests.
- Failed requests.
- Provider distribution.
- Model distribution.
- Input tokens.
- Output tokens.
- Total tokens.
- Estimated inference cost.
- Mean latency.
- P50 latency.
- P95 latency.
- Retry count.
- Fallback count.
- Time to first token.

Important:

1. Never store raw API keys.
2. Avoid collecting sensitive prompt content by default.
3. Make prompt logging opt-in.
4. Do not assume token usage is available from every provider.
5. Distinguish provider-reported usage from estimated usage.
6. Never invent token counts or cost values.
7. Keep telemetry structured and suitable for future analytics.

Design the telemetry schema to support future training and evaluation of Fused MF + FLARE.

---

# 11. Configuration Management

Create a clean configuration system.

Use environment variables for provider credentials.

Example:

```env
ROUTY_ENV=development
ROUTY_API_KEY=your_gateway_key

OPENAI_API_KEY=
NVIDIA_NIM_API_KEY=
GEMINI_API_KEY=
ANTHROPIC_API_KEY=
GROQ_API_KEY=

DATABASE_URL=

ROUTY_DEFAULT_TIMEOUT=30
ROUTY_MAX_RETRIES=3
ROUTY_ENABLE_TELEMETRY=true
```

Requirements:

- Validate required configuration at startup.
- Never expose credentials through API responses.
- Provide `.env.example`.
- Support development and production environments.
- Keep secrets outside source control.
- Support configurable provider base URLs.
- Allow custom OpenAI-compatible endpoints.

Use the existing project's configuration framework if appropriate.

---

# 12. Database and Persistence

Inspect the existing database implementation first.

Reuse the current database if it can support the required entities.

Otherwise, introduce an appropriate persistence layer.

Suggested entities:

### Provider
- id
- name
- provider_type
- base_url
- enabled
- created_at
- updated_at

### Model
- id
- public_model_id
- provider_id
- provider_model_id
- capabilities
- pricing_configuration
- enabled
- created_at
- updated_at

### InferenceRequest
- id
- request_id
- requested_model
- selected_model
- provider_id
- input_tokens
- output_tokens
- estimated_cost
- latency_ms
- status
- fallback_used
- created_at

### RoutingExecution
- id
- request_id
- routing_strategy
- selection_reason
- attempted_models
- selected_model
- execution_status

Use database migrations.

Do not introduce unnecessary database complexity.

---

# 13. Authentication and Security

Implement gateway authentication.

For Phase 1:

- Support Routy API keys.
- Validate API keys before processing inference requests.
- Keep provider credentials server-side.
- Never return secrets in API responses.
- Restrict administrative endpoints.
- Add request-size limits.
- Validate model identifiers.
- Apply sensible rate limits.
- Prevent arbitrary URL access through custom provider configuration.
- Avoid leaking internal provider errors to clients.

Custom endpoint registration must be restricted to trusted administrators. Validate URLs and block access to localhost, private network ranges, cloud metadata endpoints, and other prohibited destinations to mitigate SSRF.

Use secure defaults.

---

# 14. Developer Experience

Routy must be easy to integrate.

Create a developer-facing README with:

1. What Routy is.
2. Architecture overview.
3. Installation instructions.
4. Environment setup.
5. Starting the gateway.
6. Registering providers.
7. Configuring models.
8. Making inference requests.
9. Streaming examples.
10. Configuring fallback models.
11. Viewing telemetry.
12. Troubleshooting.

Provide a Python example:

```python
from openai import OpenAI

client = OpenAI(
    api_key="your-routy-api-key",
    base_url="http://localhost:8000/v1"
)

response = client.chat.completions.create(
    model="nvidia/llama-3.3-70b",
    messages=[
        {
            "role": "user",
            "content": "Explain distributed systems."
        }
    ]
)

print(response.choices[0].message.content)
```

Also provide a TypeScript example using the OpenAI SDK.

The developer should not need to understand individual provider APIs to use Routy.

---

# 15. Testing Requirements

Testing is mandatory.

Create unit, integration and end-to-end tests.

## Unit tests

Test:

- Provider registry.
- Model registry.
- Request validation.
- Response normalization.
- Routing decisions.
- Retry logic.
- Fallback logic.
- Telemetry collection.
- Pricing calculations.
- Authentication.

## Integration tests

Use mocked provider responses.

Test:

- OpenAI-compatible request forwarding.
- NVIDIA NIM integration.
- Gemini integration.
- Anthropic integration.
- Groq integration.
- Custom OpenAI-compatible provider integration.
- Streaming responses.
- Provider errors.
- Timeouts.
- Fallback execution.

Do not require real API keys for the standard test suite.

Add optional live integration tests that run only when the corresponding environment variables are configured.

## End-to-end tests

Verify:

1. A client sends an OpenAI-compatible request.
2. Routy authenticates the request.
3. The model registry resolves the requested model.
4. The provider abstraction executes the request.
5. The response is normalized.
6. Telemetry is recorded.
7. The client receives a valid response.

Test failure paths as well as successful execution.

---

# 16. Observability

Implement structured logging.

Every request should have a unique request ID.

Logs should capture:

- Request lifecycle.
- Provider selection.
- Execution duration.
- Retry attempts.
- Fallback attempts.
- Provider failures.
- Telemetry persistence failures.

Use structured JSON logging in production.

Do not log API keys or sensitive prompt contents.

Add basic Prometheus-compatible metrics if this fits the existing infrastructure.

Suggested metrics:

```text
routy_requests_total
routy_requests_failed_total
routy_request_duration_seconds
routy_provider_errors_total
routy_tokens_total
routy_fallback_total
routy_retry_total
```

---

# 17. Docker and Local Development

Provide:

- Dockerfile.
- Docker Compose configuration where appropriate.
- `.dockerignore`.
- `.env.example`.
- Database migration instructions.
- Local development instructions.

A developer should be able to start Routy with a documented setup process.

Ensure secrets are not baked into container images.

---

# 18. Dashboard Integration

Inspect the existing Next.js dashboard.

Do not redesign the dashboard unnecessarily during this phase.

Expose the APIs required to show:

- Total requests.
- Total tokens.
- Estimated inference expenditure.
- Provider distribution.
- Model distribution.
- Average latency.
- P95 latency.
- Success rate.
- Fallback frequency.
- Recent inference requests.

Connect the existing dashboard to actual gateway telemetry where appropriate.

Do not use hardcoded mock values in production-facing dashboard components.

If some metrics are not yet available, represent them as unavailable rather than fabricating values.

---

# 19. Architectural Requirements for Future Phases

This is extremely important.

Phase 1 must prepare Routy for its research-driven intelligence layer.

The gateway must not assume that model selection will always be static.

Introduce clean interfaces for:

### Query representation

Future input:

- Query embedding.
- Query features.
- Request metadata.

### Model representation

Future input:

- Model embeddings.
- Model metadata.
- Provider information.
- Model capabilities.
- Historical performance.

### Prediction layer

Future outputs:

- Predicted correctness probability.
- Predicted output token length.
- Estimated cost.
- Expected latency.

### Intelligent routing

Future responsibilities:

- Quality-constrained routing.
- Cost optimization.
- Latency-aware routing.
- Budget-aware routing.
- Workload adaptation.

These interfaces will allow Phase 2 to integrate Fused MF + FLARE without rewriting the gateway.

Do not implement placeholder intelligence or pretend that static routing is ML-powered.

---

# 20. Non-Goals for Phase 1

Do NOT implement the following yet:

- Fused MF + FLARE integration.
- Query embedding generation.
- Online model training.
- Reinforcement learning.
- Automated model benchmarking campaigns.
- Semantic query classification.
- Automatic model selection based on predicted correctness.
- Advanced customer-specific optimization policies.
- Enterprise billing infrastructure.
- Multi-region distributed gateway deployment.

These belong to later phases.

Focus on a reliable and extensible inference gateway.

---

# 21. Engineering Standards

Follow these principles throughout implementation:

1. Prefer clean abstractions over giant classes.
2. Use asynchronous execution for network-bound operations.
3. Use strong typing.
4. Keep provider implementations isolated.
5. Avoid unnecessary dependencies.
6. Avoid premature microservice architecture.
7. Handle errors explicitly.
8. Write tests alongside implementation.
9. Avoid hardcoded credentials, pricing and model configurations.
10. Use database migrations.
11. Document non-obvious architectural decisions.
12. Preserve backward compatibility with existing research components.
13. Do not introduce mock implementations disguised as production functionality.
14. Do not claim a provider is supported unless its implementation and tests actually work.

Prioritise correctness, reliability and maintainability.

---

# 22. Definition of Done

Phase 1 is complete only when:

- [ ] Routy starts successfully using documented instructions.
- [ ] The gateway exposes OpenAI-compatible chat completions.
- [ ] At least OpenAI, NVIDIA NIM and Gemini integrations work.
- [ ] Other listed providers have working implementations or are explicitly documented as incomplete.
- [ ] Model registration works.
- [ ] Static routing works.
- [ ] Streaming works for supported providers.
- [ ] Retry logic works.
- [ ] Fallback logic works.
- [ ] Authentication works.
- [ ] Telemetry is persisted.
- [ ] Cost estimation uses configured pricing.
- [ ] Provider errors are normalized.
- [ ] Administrative endpoints are protected.
- [ ] Dashboard metrics use real telemetry.
- [ ] Automated tests pass.
- [ ] Docker setup works.
- [ ] Documentation is complete.
- [ ] Existing research functionality remains intact.

---

# 23. Final Deliverables

At the end of implementation, provide:

1. Complete implementation.
2. Updated repository structure.
3. Architecture documentation.
4. API documentation.
5. Provider configuration guide.
6. Environment variable documentation.
7. Database migrations.
8. Automated tests.
9. Docker configuration.
10. Updated README.
11. Example Python client.
12. Example TypeScript client.
13. Example inference requests.
14. A Phase 1 completion report.

The completion report must include:

- What was implemented.
- What existing code was reused.
- What architectural decisions were made.
- What tests were executed.
- Which providers were verified.
- Which limitations remain.
- What should be implemented in Phase 2.

Do not mark features as complete simply because their files exist. Verify their actual behaviour.

---

# FINAL INSTRUCTION

Think like a senior infrastructure engineer building the foundation of a serious AI infrastructure company.

We are not building a college project or a demonstration-only LLM wrapper.

We are building **Routy**, a developer-facing inference infrastructure platform that should eventually compete on intelligent routing, cost efficiency, reliability and performance.

Keep the implementation pragmatic. Avoid overengineering, but do not compromise the architecture needed for future research integration.

First inspect the repository, understand the existing implementation, and present your implementation plan.

Then implement Phase 1 incrementally, run tests after each major component, fix regressions, and provide a detailed completion report.

**The final result must be a functional gateway, not just an architectural skeleton.**