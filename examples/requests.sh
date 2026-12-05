#!/usr/bin/env bash
# Example requests against a running Routy gateway.
#   export ROUTY_URL=http://localhost:8000 ROUTY_API_KEY=... ROUTY_ADMIN_API_KEY=...
#   bash examples/requests.sh
set -euo pipefail
URL="${ROUTY_URL:-http://localhost:8000}"
AUTH="Authorization: Bearer ${ROUTY_API_KEY:?set ROUTY_API_KEY}"
ADMIN="Authorization: Bearer ${ROUTY_ADMIN_API_KEY:?set ROUTY_ADMIN_API_KEY}"
JSON="content-type: application/json"

echo "== health / readiness"
curl -s "$URL/health"; echo
curl -s "$URL/ready"; echo

echo "== models"
curl -s "$URL/v1/models" -H "$AUTH"; echo

echo "== chat completion (response headers shown)"
curl -s -D - "$URL/v1/chat/completions" -H "$AUTH" -H "$JSON" -d '{
  "model": "nvidia/nemotron-3.5-lightning",
  "messages": [{"role": "user", "content": "Explain distributed systems in one sentence."}],
  "max_tokens": 100
}'; echo

echo "== streaming (SSE)"
curl -sN "$URL/v1/chat/completions" -H "$AUTH" -H "$JSON" -d '{
  "model": "gemini/gemini-2.5-flash",
  "messages": [{"role": "user", "content": "Count to five."}],
  "stream": true,
  "stream_options": {"include_usage": true}
}'; echo

echo "== alias + per-request fallback, deadline and tags"
curl -s "$URL/v1/chat/completions" -H "$AUTH" -H "$JSON" -d '{
  "model": "fast",
  "messages": [{"role": "user", "content": "Say hi."}],
  "routy": {"fallback_models": ["anthropic/claude-haiku-5-5"], "timeout": 15, "tags": {"example": "curl"}}
}'; echo

echo "== tool calling (Anthropic, translated from the OpenAI format)"
curl -s "$URL/v1/chat/completions" -H "$AUTH" -H "$JSON" -d '{
  "model": "anthropic/claude-sonnet-5-5",
  "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
  "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Current weather",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
  "max_tokens": 200
}'; echo

echo "== an unsupported parameter is rejected, not silently ignored"
curl -s "$URL/v1/chat/completions" -H "$AUTH" -H "$JSON" -d '{
  "model": "gemini/gemini-2.5-flash",
  "messages": [{"role": "user", "content": "hi"}],
  "logit_bias": {"50256": -100}
}'; echo

echo "== admin: providers (key presence only, never values) and telemetry"
curl -s "$URL/admin/providers" -H "$ADMIN"; echo
curl -s "$URL/admin/telemetry/summary?window_hours=24" -H "$ADMIN"; echo
curl -s "$URL/admin/telemetry/requests?limit=5" -H "$ADMIN"; echo

echo "== admin: register a custom OpenAI-compatible endpoint + model, add a price version"
cat <<'EOF'
curl -s -X POST "$URL/admin/providers" -H "$ADMIN" -H "$JSON" \
  -d '{"id": "together", "base_url": "https://api.together.xyz/v1", "api_key_env": "TOGETHER_API_KEY"}'
curl -s -X POST "$URL/admin/models" -H "$ADMIN" -H "$JSON" \
  -d '{"id": "together/llama-3.3-70b", "provider": "together", "provider_model_id": "meta-llama/Llama-3.3-70B-Instruct-Turbo"}'
curl -s -X POST "$URL/admin/pricing/together/llama-3.3-70b" -H "$ADMIN" -H "$JSON" \
  -d '{"input_per_1m_tokens": <from price page>, "output_per_1m_tokens": <from price page>, "effective_from": "2026-12-05", "source": "<url>"}'
curl -s -X PATCH "$URL/admin/models/together/llama-3.3-70b" -H "$ADMIN" -H "$JSON" -d '{"enabled": false}'
EOF
