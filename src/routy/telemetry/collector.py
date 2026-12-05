"""Asynchronous telemetry collector.

``record()`` is non-blocking (``put_nowait``) so it is safe to call from request handlers and from
streaming generators' ``finally`` blocks, including on client disconnect. A background task
batches records into the database in a worker thread. Persistence failures are logged and counted,
never surfaced to clients. Prometheus metrics are updated synchronously at record time.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging

from ..db.repository import Repository
from .metrics import Metrics
from .usage import TelemetryRecord

log = logging.getLogger(__name__)


class TelemetryCollector:
    def __init__(self, repo: Repository, metrics: Metrics, *, enabled: bool = True, queue_size: int = 10_000,
                 batch_size: int = 100):
        self.repo = repo
        self.metrics = metrics
        self.enabled = enabled
        self.batch_size = batch_size
        self._queue: asyncio.Queue[TelemetryRecord] = asyncio.Queue(maxsize=queue_size)
        self._task: asyncio.Task[None] | None = None
        self.persisted = 0
        self.dropped = 0

    def start(self) -> None:
        if self.enabled and self._task is None:
            self._task = asyncio.create_task(self._run(), name="routy-telemetry-writer")

    def record(self, rec: TelemetryRecord) -> None:
        try:
            self.metrics.observe(rec)
        except Exception:  # pragma: no cover - metrics must never break requests
            log.exception("metrics update failed")
        if not self.enabled:
            return
        try:
            self._queue.put_nowait(rec)
        except asyncio.QueueFull:
            self.dropped += 1
            self.metrics.telemetry_dropped.inc()
            log.error("telemetry queue full; record dropped", extra={"telemetry_request_id": rec.request_id})

    async def _run(self) -> None:
        while True:
            first = await self._queue.get()
            batch = [first]
            while len(batch) < self.batch_size:
                try:
                    batch.append(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            await self._write(batch)
            for _ in batch:
                self._queue.task_done()

    async def _write(self, batch: list[TelemetryRecord]) -> None:
        try:
            await asyncio.to_thread(self.repo.insert_records, batch)
            self.persisted += len(batch)
        except Exception:
            # Retry one by one so a single bad record does not lose the whole batch.
            for rec in batch:
                try:
                    await asyncio.to_thread(self.repo.insert_records, [rec])
                    self.persisted += 1
                except Exception:
                    self.metrics.telemetry_failures.inc()
                    log.exception("telemetry persistence failed", extra={"telemetry_request_id": rec.request_id})

    async def flush(self, timeout: float = 10.0) -> None:
        """Wait until every queued record has been written (used at shutdown and in tests)."""
        if self._task is None:
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._queue.join(), timeout)

    async def stop(self) -> None:
        await self.flush()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
