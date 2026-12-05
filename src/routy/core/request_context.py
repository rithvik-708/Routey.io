"""Per-request context: id, auth identity, timing and deadline. The request id is also stored in a
contextvar so every log line emitted while serving the request carries it."""

from __future__ import annotations

import contextvars
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("routy_request_id", default=None)


def new_request_id() -> str:
    return uuid.uuid4().hex


@dataclass
class RequestContext:
    request_id: str
    api_key_id: str | None = None
    org_id: str | None = None
    project_id: str | None = None
    environment: str = "live"
    key_budget_usd: float | None = None
    key_budget_action: str | None = None
    key_shadow: bool | None = None        # per-key shadow-mode override (None: project setting)
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    t0: float = field(default_factory=time.perf_counter)

    def elapsed_ms(self, now: float | None = None) -> float:
        return round(((now if now is not None else time.perf_counter()) - self.t0) * 1000, 1)
