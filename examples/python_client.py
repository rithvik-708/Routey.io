"""Calling Routy with the official OpenAI Python SDK.

    pip install openai
    ROUTY_API_KEY=... python examples/python_client.py [model]

Only base_url and api_key change compared with calling OpenAI directly.
"""

from __future__ import annotations

import os
import sys

import openai
from openai import OpenAI

BASE_URL = os.environ.get("ROUTY_URL", "http://localhost:8000") + "/v1"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "nvidia/nemotron-3.5-lightning"

client = OpenAI(api_key=os.environ["ROUTY_API_KEY"], base_url=BASE_URL)

# 1. Which models can this gateway serve right now?
print("available:", [m.id for m in client.models.list().data])

# 2. A normal completion. with_raw_response exposes Routy's headers.
raw = client.chat.completions.with_raw_response.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Explain distributed systems in two sentences."}],
    max_tokens=200,
)
response = raw.parse()
print(f"\n[{response.model} via {raw.headers.get('x-routy-provider')}, "
      f"fallback={raw.headers.get('x-routy-fallback')}, retries={raw.headers.get('x-routy-retries')}]")
print(response.choices[0].message.content)
print("usage:", response.usage)  # None if the provider did not report usage

# 3. Streaming, with provider-reported usage in the final chunk.
print("\nstreaming:")
stream = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Write a haiku about load balancers."}],
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
    if chunk.usage:
        print(f"\nusage: {chunk.usage.total_tokens} tokens")

# 4. Routy options: per-request fallbacks, deadline and telemetry tags.
response = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Say hi."}],
    extra_body={"routy": {"fallback_models": ["groq/gpt-oss-20b"], "timeout": 20, "tags": {"example": "python"}}},
)
print("\nanswered by:", response.model)

# 5. Errors use the OpenAI envelope, so the SDK raises the usual exception types.
try:
    client.chat.completions.create(model="does/not-exist", messages=[{"role": "user", "content": "hi"}])
except openai.NotFoundError as e:
    print("not found:", e.code)
try:
    client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}],
                                   extra_body={"not_a_real_param": 1})
except openai.BadRequestError as e:
    print("bad request:", e.code)
