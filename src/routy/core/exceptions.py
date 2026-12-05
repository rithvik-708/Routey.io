"""Gateway and provider errors, normalised to the OpenAI error envelope.

Provider failures are classified into an ``ErrorKind`` (the failure taxonomy is ported from
Orco-ai's ``inference.base.FailureType``/``classify_http`` and extended). The kind decides
whether a failure is retried on the same model, whether it may fall back to another model, and
which HTTP status the client sees. Upstream error bodies are logged (redacted) but only
invalid-request messages are surfaced to clients, because those are actionable and contain no
infrastructure detail.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any


class ErrorKind(StrEnum):
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    NETWORK = "network"
    UPSTREAM_SERVER = "upstream_server"
    PROTOCOL = "protocol"              # upstream returned something we could not parse
    INVALID_REQUEST = "invalid_request"
    AUTHENTICATION = "authentication"  # our server-side provider credential was rejected
    PERMISSION = "permission"          # includes provider billing / quota-account problems
    NOT_FOUND = "not_found"            # provider does not know the model id
    CONTENT_FILTER = "content_filter"
    UNSUPPORTED = "unsupported"
    CONFIG = "config"


RETRYABLE = {ErrorKind.RATE_LIMIT, ErrorKind.TIMEOUT, ErrorKind.NETWORK, ErrorKind.UPSTREAM_SERVER,
             ErrorKind.PROTOCOL}
# Never fall back on malformed requests, credential failures or policy blocks.
FALLBACK_ELIGIBLE = RETRYABLE | {ErrorKind.NOT_FOUND, ErrorKind.CONFIG}

_CLIENT_STATUS = {
    ErrorKind.RATE_LIMIT: 429,
    ErrorKind.TIMEOUT: 504,
    ErrorKind.NETWORK: 502,
    ErrorKind.UPSTREAM_SERVER: 502,
    ErrorKind.PROTOCOL: 502,
    ErrorKind.INVALID_REQUEST: 400,
    ErrorKind.AUTHENTICATION: 502,
    ErrorKind.PERMISSION: 502,
    ErrorKind.NOT_FOUND: 502,
    ErrorKind.CONTENT_FILTER: 400,
    ErrorKind.UNSUPPORTED: 400,
    ErrorKind.CONFIG: 503,
}

_CLIENT_MESSAGE = {
    ErrorKind.RATE_LIMIT: "The upstream provider is rate limiting requests. Retry later.",
    ErrorKind.TIMEOUT: "The upstream provider timed out.",
    ErrorKind.NETWORK: "Could not reach the upstream provider.",
    ErrorKind.UPSTREAM_SERVER: "The upstream provider returned a server error.",
    ErrorKind.PROTOCOL: "The upstream provider returned an invalid response.",
    ErrorKind.AUTHENTICATION: "The gateway's credentials for the upstream provider were rejected.",
    ErrorKind.PERMISSION: "The gateway's upstream provider account cannot serve this request.",
    ErrorKind.NOT_FOUND: "The upstream provider does not recognise the configured model.",
    ErrorKind.CONTENT_FILTER: "The request or response was blocked by the provider's content policy.",
    ErrorKind.CONFIG: "The model's provider is not configured on this gateway.",
}

_ERROR_TYPE = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "invalid_request_error",
    429: "rate_limit_error",
}

# Whole-token secret shapes (replaced entirely).
_SECRET_TOKENS = re.compile(
    r"sk-[A-Za-z0-9_\-]{8,}|AIza[0-9A-Za-z_\-]{20,}|nvapi-[A-Za-z0-9_\-]{8,}|gsk_[A-Za-z0-9]{8,}")
# Secrets introduced by a label (the label is kept, the value replaced).
_LABELLED_SECRET = re.compile(r"(?i)(bearer\s+|api[_-]?key[\"'=:\s]+|x-goog-api-key[\"'=:\s]+)[A-Za-z0-9._\-]{8,}")


def redact(text: str | None, limit: int = 500) -> str:
    """Remove anything that looks like a credential, then truncate."""
    if not text:
        return ""
    out = _SECRET_TOKENS.sub("[REDACTED]", text)
    out = _LABELLED_SECRET.sub(lambda m: m.group(1) + "[REDACTED]", out)
    return out[:limit]


def error_type_for(status: int) -> str:
    if status in _ERROR_TYPE:
        return _ERROR_TYPE[status]
    return "server_error" if status >= 500 else "invalid_request_error"


class GatewayError(Exception):
    """An error returned to the client in OpenAI's ``{"error": {...}}`` envelope."""

    def __init__(self, status_code: int, message: str, *, code: str | None = None,
                 param: str | None = None, error_type: str | None = None,
                 headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.code = code
        self.param = param
        self.error_type = error_type or error_type_for(status_code)
        self.headers = headers or {}

    def to_body(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": self.error_type, "param": self.param,
                          "code": self.code}}


class InvalidRequestError(GatewayError):
    def __init__(self, message: str, *, param: str | None = None, code: str = "invalid_request"):
        super().__init__(400, message, code=code, param=param)


class UnsupportedParameterError(GatewayError):
    def __init__(self, params: list[str], target: str, reason: str | None = None):
        names = ", ".join(sorted(params))
        msg = f"Unsupported parameter(s) for {target}: {names}."
        if reason:
            msg += f" {reason}"
        super().__init__(400, msg, code="unsupported_parameter", param=sorted(params)[0] if params else None)
        self.params = params


class ModelNotFoundError(GatewayError):
    def __init__(self, model: str, detail: str = "does not exist or is not available on this gateway"):
        super().__init__(404, f"The model '{model}' {detail}.", code="model_not_found", param="model")


class ProviderError(Exception):
    """A classified failure from one upstream attempt."""

    def __init__(self, kind: ErrorKind, message: str = "", *, provider: str = "",
                 upstream_status: int | None = None, retry_after: float | None = None,
                 client_message: str | None = None):
        super().__init__(message or kind.value)
        self.kind = kind
        self.detail = redact(message, 1000)
        self.provider = provider
        self.upstream_status = upstream_status
        self.retry_after = retry_after
        self._client_message = client_message

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE

    @property
    def fallback_eligible(self) -> bool:
        return self.kind in FALLBACK_ELIGIBLE

    def to_gateway_error(self) -> GatewayError:
        status = _CLIENT_STATUS[self.kind]
        if self.kind in (ErrorKind.INVALID_REQUEST, ErrorKind.UNSUPPORTED):
            msg = self._client_message or f"The upstream provider rejected the request: {redact(self.detail, 400)}"
        else:
            msg = self._client_message or _CLIENT_MESSAGE.get(self.kind, "Upstream provider error.")
        headers = {}
        if self.kind == ErrorKind.RATE_LIMIT and self.retry_after:
            headers["Retry-After"] = str(int(max(1, round(self.retry_after))))
        code = {ErrorKind.AUTHENTICATION: "provider_authentication_failed",
                ErrorKind.PERMISSION: "provider_permission_denied",
                ErrorKind.NOT_FOUND: "provider_model_not_found",
                ErrorKind.CONTENT_FILTER: "content_filter",
                ErrorKind.CONFIG: "provider_not_configured"}.get(self.kind, f"upstream_{self.kind.value}")
        return GatewayError(status, msg, code=code, headers=headers)


class DeadlineExceeded(ProviderError):
    def __init__(self, message: str = "request deadline exceeded"):
        super().__init__(ErrorKind.TIMEOUT, message, client_message="The request deadline was exceeded.")


def classify_http(status: int) -> ErrorKind:
    """Map an upstream HTTP status to an ErrorKind (extends Orco-ai's classify_http)."""
    if status == 429:
        return ErrorKind.RATE_LIMIT
    if status in (408, 504):
        return ErrorKind.TIMEOUT
    if status == 401:
        return ErrorKind.AUTHENTICATION
    if status in (402, 403):
        return ErrorKind.PERMISSION
    if status in (404, 410):  # 410 Gone: model retired by the provider (seen live on NVIDIA NIM)
        return ErrorKind.NOT_FOUND
    if status >= 500:  # includes Anthropic 529 overloaded
        return ErrorKind.UPSTREAM_SERVER
    return ErrorKind.INVALID_REQUEST


def parse_retry_after(headers: Any) -> float | None:
    """Seconds from a Retry-After header (delta-seconds form; ported from Orco-ai)."""
    if not headers:
        return None
    val = headers.get("retry-after") or headers.get("Retry-After")
    if not val:
        return None
    try:
        return max(0.0, float(val))
    except ValueError:
        return None
