"""Request authentication: resolves a bearer token to a ``Principal``.

Order: the platform admin key (``ROUTY_ADMIN_API_KEY``), the legacy env inference keys
(``ROUTY_API_KEY(S)``, which authenticate into the default org/project), then database keys
(``rty-live-…`` / ``rty-test-…``) looked up by prefix and verified with a peppered HMAC.

Database lookups are cached in memory for ``ttl`` seconds (positive and negative), so the hot path
does not hit the database per request. Revocation through this process evicts the cache entry
immediately; other gateway processes observe it within ``ttl`` seconds (documented limitation).
``last_used_at`` is written at most once per cache refresh, never per request.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from ..db.models import DEFAULT_ORG_ID, DEFAULT_PROJECT_ID
from ..db.tenancy import TenancyRepository, TenantScope
from .apikeys import KeyHasher, lookup_prefix
from .security import KeyStore, key_id

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Principal:
    kind: str                         # platform_admin | legacy | api_key
    key_id: str
    org_id: str | None                # None only for the platform admin
    project_id: str | None = None
    scopes: frozenset[str] = field(default_factory=frozenset)
    environment: str = "live"
    rpm: int | None = None
    tpm: int | None = None
    monthly_budget_usd: float | None = None
    budget_action: str | None = None
    shadow_mode: bool | None = None

    @property
    def is_platform_admin(self) -> bool:
        return self.kind == "platform_admin"

    def has(self, scope: str) -> bool:
        return scope in self.scopes

    @property
    def scope(self) -> TenantScope | None:
        return TenantScope(self.org_id, self.project_id) if self.org_id else None


@dataclass
class _Entry:
    principal: Principal | None
    expires: float                       # cache-entry expiry (monotonic clock)
    key_expires_at: datetime | None      # the API key's own expiry (wall clock)


class Authenticator:
    def __init__(self, keystore: KeyStore, tenancy: TenancyRepository, hasher: KeyHasher, *, ttl: float = 30.0,
                 clock: Callable[[], float] = time.monotonic, max_entries: int = 50_000):
        self.keystore = keystore
        self.tenancy = tenancy
        self.hasher = hasher
        self.ttl = ttl
        self._clock = clock
        self._cache: dict[str, _Entry] = {}
        self._max = max_entries
        self._touch_tasks: set[asyncio.Task[None]] = set()

    @staticmethod
    def _cache_key(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    async def authenticate(self, token: str) -> Principal | None:
        if self.keystore.is_admin_key(token):
            return Principal(kind="platform_admin", key_id=key_id(token), org_id=None,
                             scopes=frozenset({"admin", "platform"}))
        if self.keystore.is_inference_key(token):
            return Principal(kind="legacy", key_id=key_id(token), org_id=DEFAULT_ORG_ID,
                             project_id=DEFAULT_PROJECT_ID, scopes=frozenset({"inference", "route_only"}))
        prefix = lookup_prefix(token)
        if prefix is None:
            return None
        ck = self._cache_key(token)
        now = self._clock()
        hit = self._cache.get(ck)
        if hit is not None and hit.expires > now:
            if hit.key_expires_at is not None and hit.key_expires_at <= datetime.now(UTC):
                return None
            return hit.principal
        principal, key_expires_at = await self._lookup(token, prefix)
        if len(self._cache) >= self._max:
            self._cache.clear()
        self._cache[ck] = _Entry(principal, now + self.ttl, key_expires_at)
        return principal

    async def _lookup(self, token: str, prefix: str) -> tuple[Principal | None, datetime | None]:
        found = await self.tenancy.find_key_by_prefix(prefix)
        if found is None:
            return None, None
        row, org = found
        if not self.hasher.verify(token, row.hashed_key):
            return None, None
        now = datetime.now(UTC)
        expires = row.expires_at if row.expires_at is None or row.expires_at.tzinfo else \
            row.expires_at.replace(tzinfo=UTC)
        if row.revoked_at is not None or (expires is not None and expires <= now) or org.status != "active":
            return None, None
        self._touch(row.id, now)
        return Principal(kind="api_key", key_id=row.id, org_id=row.organization_id, project_id=row.project_id,
                         scopes=frozenset(row.scopes or ()), environment=row.environment, rpm=row.rpm,
                         tpm=row.tpm, monthly_budget_usd=row.monthly_budget_usd,
                         budget_action=row.budget_action, shadow_mode=row.shadow_mode), expires

    def _touch(self, kid: str, at: datetime) -> None:
        async def run() -> None:
            try:
                await self.tenancy.touch_key(kid, at)
            except Exception:  # pragma: no cover - best effort bookkeeping
                log.warning("could not update api key last_used_at", exc_info=True)

        task = asyncio.create_task(run())
        self._touch_tasks.add(task)
        task.add_done_callback(self._touch_tasks.discard)

    def invalidate(self) -> None:
        """Drop every cached lookup (after a revoke, key update or organization status change)."""
        self._cache.clear()
