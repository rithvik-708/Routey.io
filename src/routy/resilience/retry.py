"""Retry policy (exponential backoff with full jitter, Retry-After aware) and a retry budget.

The budget prevents retry storms: across the whole process, retries may not exceed
``min_retries + ratio * requests`` within a sliding window. When a provider is down, requests
fail over to fallbacks (or fail fast) instead of multiplying load on the failing upstream.
"""

from __future__ import annotations

import random
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from ..core.exceptions import ProviderError


@dataclass
class RetryPolicy:
    max_retries: int = 2            # retries per candidate model (attempts = max_retries + 1)
    base_delay: float = 0.25
    max_delay: float = 4.0
    max_retry_after: float = 10.0   # a longer Retry-After skips straight to fallback
    max_total_attempts: int = 6     # across all candidates of one request

    def backoff(self, retry_number: int, rng: Callable[[], float] = random.random) -> float:
        """Full-jitter exponential backoff for the n-th retry (0-based)."""
        cap = min(self.max_delay, self.base_delay * (2 ** retry_number))
        return rng() * cap

    def delay_for(self, error: ProviderError, retry_number: int,
                  rng: Callable[[], float] = random.random) -> float | None:
        """Seconds to wait before retrying, or None if this error should not be retried here."""
        if not error.retryable or retry_number >= self.max_retries:
            return None
        if error.retry_after is not None:
            if error.retry_after > self.max_retry_after:
                return None
            return error.retry_after
        return self.backoff(retry_number, rng)


class RetryBudget:
    def __init__(self, ratio: float = 0.2, min_retries: int = 10, window_s: float = 10.0,
                 clock: Callable[[], float] = time.monotonic):
        self.ratio = ratio
        self.min_retries = min_retries
        self.window_s = window_s
        self._clock = clock
        self._requests: deque[float] = deque()
        self._retries: deque[float] = deque()
        self._lock = threading.Lock()

    def _trim(self, now: float) -> None:
        for q in (self._requests, self._retries):
            while q and now - q[0] > self.window_s:
                q.popleft()

    def record_request(self) -> None:
        with self._lock:
            now = self._clock()
            self._trim(now)
            self._requests.append(now)

    def try_acquire(self) -> bool:
        with self._lock:
            now = self._clock()
            self._trim(now)
            if len(self._retries) < self.min_retries + self.ratio * len(self._requests):
                self._retries.append(now)
                return True
            return False
