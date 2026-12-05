"""OpenAI-compatible request schemas and validation.

Policy: every parameter the OpenAI Chat Completions / Completions APIs define is accepted at the
schema level and either forwarded, translated, or explicitly reported by the target provider
(see ``providers.base.ParamCheck``). Parameters OpenAI does not define are rejected with a 400
``unsupported_parameter`` error instead of being silently ignored. Routy-specific options travel
in a ``routy`` object (``extra_body={"routy": {...}}`` in the OpenAI SDK).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..registry.schemas import MODEL_ID_RE

MAX_MESSAGES = 4096
MAX_TOOLS = 256


class RoutyOptions(BaseModel):
    """Routy request extension. Passed by OpenAI SDK clients via ``extra_body={"routy": {...}}``."""

    model_config = ConfigDict(extra="forbid")

    fallback: bool | None = Field(None, description="Set false to disable fallback for this request")
    fallback_models: list[str] | None = Field(None, max_length=10)
    tags: dict[str, str] = Field(default_factory=dict)
    timeout: float | None = Field(None, gt=0, le=600, description="Per-request deadline in seconds")

    @field_validator("tags")
    @classmethod
    def _tags(cls, v: dict[str, str]) -> dict[str, str]:
        if len(v) > 16:
            raise ValueError("at most 16 tags")
        for k, val in v.items():
            if not (0 < len(k) <= 64) or len(val) > 256:
                raise ValueError("tag keys must be 1-64 chars and values <= 256 chars")
        return v

    @field_validator("fallback_models")
    @classmethod
    def _fb(cls, v: list[str] | None) -> list[str] | None:
        for m in v or []:
            if not MODEL_ID_RE.match(m):
                raise ValueError(f"invalid model id in fallback_models: {m!r}")
        return v


class FunctionDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=128)
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


class ToolDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["function"] = "function"
    function: FunctionDef


class ToolCallFunction(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    arguments: str = ""


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatMessage(BaseModel):
    # Messages may carry fields newer than this schema (e.g. "audio"); providers decide what to do.
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "developer", "user", "assistant", "tool", "function"]
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None

    @model_validator(mode="after")
    def _shape(self) -> ChatMessage:
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("tool messages require tool_call_id")
        if self.role in ("system", "developer", "user") and self.content is None:
            raise ValueError(f"{self.role} messages require content")
        if isinstance(self.content, list):
            for part in self.content:
                if not isinstance(part, dict) or not isinstance(part.get("type"), str):
                    raise ValueError("each content part must be an object with a 'type'")
        return self

    def text_parts(self) -> list[str]:
        if isinstance(self.content, str):
            return [self.content]
        if isinstance(self.content, list):
            return [p.get("text", "") for p in self.content if p.get("type") == "text"]
        return []

    def has_image(self) -> bool:
        return isinstance(self.content, list) and any(p.get("type") == "image_url" for p in self.content)


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="allow")

    include_usage: bool | None = None


class _BaseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    stream: bool = False
    stream_options: StreamOptions | None = None
    routy: RoutyOptions | None = None

    @field_validator("model")
    @classmethod
    def _model(cls, v: str) -> str:
        if not MODEL_ID_RE.match(v):
            raise ValueError("model must be 1-200 chars of [A-Za-z0-9._:/@+-]")
        return v

    def used_params(self) -> set[str]:
        """OpenAI parameters the client explicitly set (excluding model/messages/prompt/routy)."""
        skip = {"model", "messages", "prompt", "routy", "stream"}
        return {k for k in self.model_fields_set if k not in skip and getattr(self, k) is not None}

    @property
    def wants_stream_usage(self) -> bool:
        return bool(self.stream and self.stream_options and self.stream_options.include_usage)


class ChatCompletionRequest(_BaseRequest):
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_MESSAGES)
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, ge=0, le=1)
    n: int | None = Field(None, ge=1, le=16)
    stop: str | list[str] | None = None
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    presence_penalty: float | None = Field(None, ge=-2, le=2)
    frequency_penalty: float | None = Field(None, ge=-2, le=2)
    logit_bias: dict[str, float] | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = Field(None, ge=0, le=20)
    user: str | None = Field(None, max_length=512)
    seed: int | None = None
    tools: list[ToolDef] | None = Field(None, max_length=MAX_TOOLS)
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    response_format: dict[str, Any] | None = None
    # Accepted so they can be forwarded to OpenAI-compatible providers or explicitly reported.
    functions: list[dict[str, Any]] | None = None
    function_call: str | dict[str, Any] | None = None
    service_tier: str | None = None
    store: bool | None = None
    metadata: dict[str, str] | None = None
    reasoning_effort: str | None = None
    modalities: list[str] | None = None
    audio: dict[str, Any] | None = None
    prediction: dict[str, Any] | None = None
    web_search_options: dict[str, Any] | None = None
    verbosity: str | None = None

    @field_validator("stop")
    @classmethod
    def _stop(cls, v: str | list[str] | None) -> str | list[str] | None:
        if isinstance(v, list) and len(v) > 4:
            raise ValueError("at most 4 stop sequences")
        return v

    @field_validator("tool_choice")
    @classmethod
    def _tool_choice(cls, v: str | dict[str, Any] | None) -> str | dict[str, Any] | None:
        if isinstance(v, str) and v not in ("none", "auto", "required"):
            raise ValueError("tool_choice must be 'none', 'auto', 'required' or a function object")
        if isinstance(v, dict) and not (v.get("type") == "function" and isinstance(v.get("function"), dict)
                                        and v["function"].get("name")):
            raise ValueError("tool_choice object must be {'type': 'function', 'function': {'name': ...}}")
        return v

    @field_validator("response_format")
    @classmethod
    def _rf(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
        if v is not None and v.get("type") not in ("text", "json_object", "json_schema"):
            raise ValueError("response_format.type must be text, json_object or json_schema")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> ChatCompletionRequest:
        if self.tool_choice not in (None, "none") and not self.tools:
            raise ValueError("tool_choice requires tools")
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options is only allowed when stream is true")
        return self

    @property
    def output_token_limit(self) -> int | None:
        return self.max_completion_tokens or self.max_tokens


class CompletionRequest(_BaseRequest):
    prompt: str | list[str] = Field(...)
    suffix: str | None = None
    max_tokens: int | None = Field(None, ge=1)
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, ge=0, le=1)
    n: int | None = Field(None, ge=1, le=16)
    logprobs: int | None = Field(None, ge=0, le=5)
    echo: bool | None = None
    stop: str | list[str] | None = None
    presence_penalty: float | None = Field(None, ge=-2, le=2)
    frequency_penalty: float | None = Field(None, ge=-2, le=2)
    best_of: int | None = Field(None, ge=1, le=20)
    logit_bias: dict[str, float] | None = None
    user: str | None = Field(None, max_length=512)
    seed: int | None = None

    @field_validator("prompt")
    @classmethod
    def _prompt(cls, v: str | list[str]) -> str | list[str]:
        if isinstance(v, list) and (not v or len(v) > 128):
            raise ValueError("prompt list must contain 1-128 strings")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> CompletionRequest:
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options is only allowed when stream is true")
        return self

    @property
    def output_token_limit(self) -> int | None:
        return self.max_tokens


AnyRequest = ChatCompletionRequest | CompletionRequest


@dataclass(frozen=True)
class RequestFeatures:
    """Content-free request features: safe to log by default and useful as future routing input."""

    endpoint: str
    n_messages: int
    input_chars: int
    has_system: bool
    has_tools: bool
    n_tools: int
    has_images: bool
    json_mode: bool
    max_output_tokens: int | None
    temperature: float | None
    stream: bool

    @classmethod
    def from_request(cls, req: AnyRequest) -> RequestFeatures:
        if isinstance(req, ChatCompletionRequest):
            chars = sum(len(t) for m in req.messages for t in m.text_parts())
            return cls(endpoint="chat.completions", n_messages=len(req.messages), input_chars=chars,
                       has_system=any(m.role in ("system", "developer") for m in req.messages),
                       has_tools=bool(req.tools), n_tools=len(req.tools or []),
                       has_images=any(m.has_image() for m in req.messages),
                       json_mode=bool(req.response_format and req.response_format.get("type") != "text"),
                       max_output_tokens=req.output_token_limit, temperature=req.temperature, stream=req.stream)
        prompts = [req.prompt] if isinstance(req.prompt, str) else req.prompt
        return cls(endpoint="completions", n_messages=len(prompts), input_chars=sum(len(p) for p in prompts),
                   has_system=False, has_tools=False, n_tools=0, has_images=False, json_mode=False,
                   max_output_tokens=req.max_tokens, temperature=req.temperature, stream=req.stream)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)
