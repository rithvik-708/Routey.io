"""Stamp provider responses into consistent OpenAI-compatible shapes.

Every response, whatever the provider, gets ``id`` = ``chatcmpl-<request id>`` (``cmpl-`` for legacy
completions), ``created`` and ``model`` = the *Routy* model id that served the request (the
provider's own model id and response id stay in telemetry/logs). Usage is included only when the
provider reported it.
"""

from __future__ import annotations

import json
import time
from typing import Any

from ..providers.base import ProviderResponse, Usage


def response_id(request_id: str, endpoint: str) -> str:
    return ("cmpl-" if endpoint == "completions" else "chatcmpl-") + request_id


def normalize_response(resp: ProviderResponse, *, request_id: str, model_id: str, endpoint: str) -> dict[str, Any]:
    body = dict(resp.body)
    body["id"] = response_id(request_id, endpoint)
    body["object"] = "text_completion" if endpoint == "completions" else "chat.completion"
    body["created"] = int(body.get("created") or time.time())
    body["model"] = model_id
    usage = resp.usage.to_openai()
    if usage is not None:
        body["usage"] = usage
    else:
        body.pop("usage", None)
    return body


def normalize_chunk(chunk: dict[str, Any], *, request_id: str, model_id: str, endpoint: str,
                    created: int) -> dict[str, Any]:
    out = dict(chunk)
    out["id"] = response_id(request_id, endpoint)
    out["object"] = "text_completion" if endpoint == "completions" else "chat.completion.chunk"
    out["created"] = created
    out["model"] = model_id
    out.pop("usage", None)
    return out


def usage_chunk(usage: Usage, *, request_id: str, model_id: str, endpoint: str, created: int) -> dict[str, Any] | None:
    u = usage.to_openai()
    if u is None:
        return None
    return {"id": response_id(request_id, endpoint),
            "object": "text_completion" if endpoint == "completions" else "chat.completion.chunk",
            "created": created, "model": model_id, "choices": [], "usage": u}


def sse(data: dict[str, Any] | str) -> bytes:
    payload = data if isinstance(data, str) else json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    return f"data: {payload}\n\n".encode()


SSE_DONE = sse("[DONE]")
