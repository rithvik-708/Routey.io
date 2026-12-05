"""In-process background job runner backed by the ``jobs`` table.

Single node: a job runs as an asyncio task in the gateway that accepted it. Jobs left queued or running
by a stopped process are marked failed at startup (they are idempotent and can be re-submitted). A
distributed worker (arq + Redis) can replace ``JobRunner`` behind the same interface (2D).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ..db.jobs import JobRepository
from ..db.models import JobRow

log = logging.getLogger(__name__)


@dataclass
class JobContext:
    job_id: str
    org_id: str | None
    actor: str | None
    repo: JobRepository

    async def progress(self, fraction: float) -> None:
        await self.repo.mark(self.job_id, progress=round(max(0.0, min(1.0, fraction)), 4))


Handler = Callable[[JobContext, dict[str, Any]], Awaitable[dict[str, Any]]]


class JobError(RuntimeError):
    """A handler failure whose message is safe to show to the job's owner."""


class JobRunner:
    def __init__(self, repo: JobRepository, *, timeout_s: float = 1800.0):
        self.repo = repo
        self.timeout_s = timeout_s
        self.handlers: dict[str, Handler] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def register(self, kind: str, handler: Handler) -> None:
        self.handlers[kind] = handler

    async def startup(self) -> None:
        n = await self.repo.fail_orphans()
        if n:
            log.warning("marked interrupted jobs as failed", extra={"count": n})

    async def submit(self, org_id: str | None, kind: str, params: dict[str, Any], actor: str | None) -> JobRow:
        if kind not in self.handlers:
            raise KeyError(kind)
        row = await self.repo.create(org_id, kind, params, actor)
        task = asyncio.create_task(self._run(row.id, org_id, kind, params, actor), name=f"routy-job-{row.id}")
        self._tasks[row.id] = task
        job_id = row.id

        def _done(_t: asyncio.Task[None]) -> None:
            self._tasks.pop(job_id, None)

        task.add_done_callback(_done)
        return row

    async def _run(self, job_id: str, org_id: str | None, kind: str, params: dict[str, Any],
                   actor: str | None) -> None:
        now = lambda: datetime.now(UTC)  # noqa: E731
        await self.repo.mark(job_id, status="running", started_at=now())
        try:
            result = await asyncio.wait_for(self.handlers[kind](JobContext(job_id, org_id, actor, self.repo), params),
                                            self.timeout_s)
        except asyncio.CancelledError:
            await asyncio.shield(self.repo.mark(job_id, status="failed", error="cancelled (gateway shutdown)",
                                                finished_at=now()))
            raise
        except JobError as e:
            await self.repo.mark(job_id, status="failed", error=str(e)[:2000], finished_at=now())
        except TimeoutError:
            await self.repo.mark(job_id, status="failed", error=f"timed out after {self.timeout_s:.0f}s",
                                 finished_at=now())
        except Exception as e:  # internal detail is logged, not returned
            log.exception("job failed", extra={"job_id": job_id, "kind": kind})
            await self.repo.mark(job_id, status="failed", error=f"internal error ({type(e).__name__})",
                                 finished_at=now())
        else:
            await self.repo.mark(job_id, status="succeeded", progress=1.0, result=result, finished_at=now())

    async def wait(self, job_id: str) -> None:
        task = self._tasks.get(job_id)
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
