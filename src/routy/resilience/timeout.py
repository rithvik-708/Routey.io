"""Request deadlines: one budget shared by every attempt and backoff sleep of a request."""

from __future__ import annotations

import time
from collections.abc import Callable


class Deadline:
    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self.start = clock()
        self.expires_at = self.start + seconds

    def remaining(self) -> float:
        return max(0.0, self.expires_at - self._clock())

    @property
    def expired(self) -> bool:
        return self.remaining() <= 0

    def attempt_timeout(self, per_attempt: float) -> float:
        """Per-attempt timeout, never beyond the request deadline."""
        return min(per_attempt, self.remaining())
