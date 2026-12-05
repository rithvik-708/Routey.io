"""Tenancy data access: organizations, projects, API keys, provider credentials and the audit log.

Every method that touches org-owned rows takes an explicit ``TenantScope`` and filters on
``organization_id`` in the SQL itself, so a row of another organization is indistinguishable from a
missing row (callers turn ``None`` into 404). The only unscoped reads are the platform-admin
organization listing and ``find_key_by_prefix`` (authentication happens before a scope exists).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from ..core.apikeys import new_id
from .engine import make_async_session_factory
from .models import (
    DEFAULT_ORG_ID,
    DEFAULT_PROJECT_ID,
    ApiKeyRow,
    AuditLogRow,
    OrganizationRow,
    PolicyRow,
    ProjectRow,
    ProviderCredentialRow,
)

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).isoformat()


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:63]
    return s or "org"


def valid_slug(slug: str) -> bool:
    return bool(_SLUG_RE.match(slug))


@dataclass(frozen=True)
class TenantScope:
    org_id: str
    project_id: str | None = None


class Conflict(ValueError):
    pass


# ------------------------------------------------------------------------------------- views
def org_view(r: OrganizationRow) -> dict[str, Any]:
    return {"id": r.id, "object": "organization", "slug": r.slug, "name": r.name, "status": r.status,
            "allow_platform_keys": r.allow_platform_keys, "monthly_budget_usd": r.monthly_budget_usd,
            "budget_action": r.budget_action, "created_at": _iso(r.created_at),
            "updated_at": _iso(r.updated_at)}


PROJECT_FIELDS = ("name", "status", "default_policy", "escalation_model", "baseline_model", "log_bodies",
                  "shadow_mode", "cache_enabled", "cache_ttl_s", "monthly_budget_usd", "budget_action")


def project_view(r: ProjectRow) -> dict[str, Any]:
    return {"id": r.id, "object": "project", "organization_id": r.organization_id, "slug": r.slug,
            **{f: getattr(r, f) for f in PROJECT_FIELDS},
            "created_at": _iso(r.created_at), "updated_at": _iso(r.updated_at)}


KEY_FIELDS = ("name", "rpm", "tpm", "monthly_budget_usd", "budget_action", "cache_enabled", "shadow_mode")


def key_view(r: ApiKeyRow) -> dict[str, Any]:
    """Public metadata of a key. Never includes the digest."""
    return {"id": r.id, "object": "api_key", "organization_id": r.organization_id, "project_id": r.project_id,
            "prefix": r.prefix, "environment": r.environment, "scopes": list(r.scopes),
            **{f: getattr(r, f) for f in KEY_FIELDS},
            "created_by": r.created_by, "created_at": _iso(r.created_at), "expires_at": _iso(r.expires_at),
            "last_used_at": _iso(r.last_used_at), "revoked_at": _iso(r.revoked_at),
            "active": r.revoked_at is None}


def credential_view(r: ProviderCredentialRow) -> dict[str, Any]:
    """Public metadata of a BYOK credential. Never includes the secret or its ciphertext."""
    return {"id": r.id, "object": "provider_credential", "organization_id": r.organization_id,
            "provider": r.provider_id, "base_url": r.base_url, "key_version": r.key_version,
            "secret_hint": f"...{r.secret_hint}" if r.secret_hint else None, "status": r.status,
            "last_checked_at": _iso(r.last_checked_at), "last_error": r.last_error,
            "created_at": _iso(r.created_at), "updated_at": _iso(r.updated_at)}


POLICY_FIELDS = ("alias", "mode", "accuracy_threshold", "candidates", "excluded_models", "max_cost_usd",
                 "max_latency_ms", "fallback", "escalation_model")


def policy_view(r: PolicyRow) -> dict[str, Any]:
    return {"id": r.id, "object": "policy", "organization_id": r.organization_id, "project_id": r.project_id,
            **{f: getattr(r, f) for f in POLICY_FIELDS},
            "created_at": _iso(r.created_at), "updated_at": _iso(r.updated_at)}


def audit_view(r: AuditLogRow) -> dict[str, Any]:
    return {"id": r.id, "organization_id": r.organization_id, "actor": r.actor, "action": r.action,
            "target_type": r.target_type, "target_id": r.target_id, "details": r.details,
            "created_at": _iso(r.created_at)}


class TenancyRepository:
    def __init__(self, engine: AsyncEngine):
        self.engine = engine
        self.sessions: async_sessionmaker[AsyncSession] = make_async_session_factory(engine)

    @staticmethod
    def _audit(s: AsyncSession, org_id: str | None, actor: str, action: str, target_type: str,
               target_id: str | None, details: dict[str, Any] | None = None) -> None:
        s.add(AuditLogRow(organization_id=org_id, actor=actor, action=action, target_type=target_type,
                          target_id=target_id, details=details or {}, created_at=_now()))

    async def record_audit(self, scope: TenantScope | None, actor: str, action: str, target_type: str,
                           target_id: str | None, details: dict[str, Any] | None = None) -> None:
        async with self.sessions.begin() as s:
            self._audit(s, scope.org_id if scope else None, actor, action, target_type, target_id, details)

    # ============================================================= organizations (platform)
    async def ensure_default_tenant(self) -> None:
        """Idempotent get-or-create of the default org/project (also seeded by migration 0002)."""
        now = _now()
        try:
            async with self.sessions.begin() as s:
                if await s.get(OrganizationRow, DEFAULT_ORG_ID) is None:
                    s.add(OrganizationRow(id=DEFAULT_ORG_ID, slug="default", name="Default organization",
                                          status="active", allow_platform_keys=True, created_at=now, updated_at=now))
                    await s.flush()
                if await s.get(ProjectRow, DEFAULT_PROJECT_ID) is None:
                    s.add(ProjectRow(id=DEFAULT_PROJECT_ID, organization_id=DEFAULT_ORG_ID, slug="default",
                                     name="Default project", status="active", shadow_mode=False,
                                     cache_enabled=False, created_at=now, updated_at=now))
        except IntegrityError:  # another worker created it concurrently
            pass

    async def create_org(self, *, name: str, slug: str, allow_platform_keys: bool, actor: str) -> OrganizationRow:
        now = _now()
        row = OrganizationRow(id=new_id("org"), slug=slug, name=name, status="active",
                              allow_platform_keys=allow_platform_keys, created_at=now, updated_at=now)
        try:
            async with self.sessions.begin() as s:
                s.add(row)
                await s.flush()
                s.add(ProjectRow(id=new_id("prj"), organization_id=row.id, slug="default", name="Default project",
                                 status="active", shadow_mode=False, cache_enabled=False, created_at=now,
                                 updated_at=now))
                self._audit(s, row.id, actor, "organization.create", "organization", row.id,
                            {"slug": slug, "allow_platform_keys": allow_platform_keys})
        except IntegrityError:
            raise Conflict(f"an organization with slug {slug!r} already exists") from None
        return row

    async def list_orgs(self) -> list[OrganizationRow]:
        async with self.sessions() as s:
            return list(await s.scalars(select(OrganizationRow).order_by(OrganizationRow.created_at)))

    async def get_org(self, org_id: str) -> OrganizationRow | None:
        async with self.sessions() as s:
            return await s.get(OrganizationRow, org_id)

    async def update_org(self, org_id: str, changes: dict[str, Any], actor: str) -> OrganizationRow | None:
        async with self.sessions.begin() as s:
            row = await s.get(OrganizationRow, org_id)
            if row is None:
                return None
            for k, v in changes.items():
                setattr(row, k, v)
            row.updated_at = _now()
            self._audit(s, org_id, actor, "organization.update", "organization", org_id, changes)
            return row

    # ========================================================================= projects
    async def create_project(self, scope: TenantScope, *, slug: str, name: str, fields: dict[str, Any],
                             actor: str) -> ProjectRow:
        now = _now()
        row = ProjectRow(id=new_id("prj"), organization_id=scope.org_id, slug=slug, name=name, status="active",
                         shadow_mode=False, cache_enabled=False, created_at=now, updated_at=now)
        for k, v in fields.items():
            setattr(row, k, v)
        try:
            async with self.sessions.begin() as s:
                s.add(row)
                await s.flush()
                self._audit(s, scope.org_id, actor, "project.create", "project", row.id, {"slug": slug, **fields})
        except IntegrityError:
            raise Conflict(f"a project with slug {slug!r} already exists in this organization") from None
        return row

    async def list_projects(self, scope: TenantScope) -> list[ProjectRow]:
        async with self.sessions() as s:
            return list(await s.scalars(select(ProjectRow).where(ProjectRow.organization_id == scope.org_id)
                                        .order_by(ProjectRow.created_at)))

    async def get_project(self, scope: TenantScope, project_id: str) -> ProjectRow | None:
        async with self.sessions() as s:
            return await s.scalar(select(ProjectRow).where(ProjectRow.id == project_id,
                                                           ProjectRow.organization_id == scope.org_id))

    async def update_project(self, scope: TenantScope, project_id: str, changes: dict[str, Any],
                             actor: str) -> ProjectRow | None:
        async with self.sessions.begin() as s:
            row = await s.scalar(select(ProjectRow).where(ProjectRow.id == project_id,
                                                          ProjectRow.organization_id == scope.org_id))
            if row is None:
                return None
            for k, v in changes.items():
                setattr(row, k, v)
            row.updated_at = _now()
            self._audit(s, scope.org_id, actor, "project.update", "project", project_id, changes)
            return row

    # ========================================================================= API keys
    async def create_key(self, scope: TenantScope, *, project_id: str | None, name: str, prefix: str,
                         hashed_key: str, environment: str, scopes: list[str], fields: dict[str, Any],
                         expires_at: datetime | None, actor: str) -> ApiKeyRow:
        row = ApiKeyRow(id=new_id("key"), organization_id=scope.org_id, project_id=project_id, name=name,
                        prefix=prefix, hashed_key=hashed_key, environment=environment, scopes=scopes,
                        created_by=actor, created_at=_now(), expires_at=expires_at)
        for k, v in fields.items():
            setattr(row, k, v)
        try:
            async with self.sessions.begin() as s:
                if project_id is not None and await s.scalar(
                        select(ProjectRow.id).where(ProjectRow.id == project_id,
                                                    ProjectRow.organization_id == scope.org_id)) is None:
                    raise LookupError(project_id)
                s.add(row)
                await s.flush()
                self._audit(s, scope.org_id, actor, "api_key.create", "api_key", row.id,
                            {"name": name, "project_id": project_id, "scopes": scopes, "environment": environment,
                             "prefix": prefix})
        except IntegrityError:
            raise Conflict("key prefix collision; retry") from None
        return row

    async def list_keys(self, scope: TenantScope, project_id: str | None = None,
                        include_revoked: bool = False) -> list[ApiKeyRow]:
        q = select(ApiKeyRow).where(ApiKeyRow.organization_id == scope.org_id)
        if project_id is not None:
            q = q.where(ApiKeyRow.project_id == project_id)
        if not include_revoked:
            q = q.where(ApiKeyRow.revoked_at.is_(None))
        async with self.sessions() as s:
            return list(await s.scalars(q.order_by(ApiKeyRow.created_at)))

    async def get_key(self, scope: TenantScope, key_id: str) -> ApiKeyRow | None:
        async with self.sessions() as s:
            return await s.scalar(select(ApiKeyRow).where(ApiKeyRow.id == key_id,
                                                          ApiKeyRow.organization_id == scope.org_id))

    async def update_key(self, scope: TenantScope, key_id: str, changes: dict[str, Any],
                         actor: str) -> ApiKeyRow | None:
        async with self.sessions.begin() as s:
            row = await s.scalar(select(ApiKeyRow).where(ApiKeyRow.id == key_id,
                                                         ApiKeyRow.organization_id == scope.org_id))
            if row is None:
                return None
            for k, v in changes.items():
                setattr(row, k, v)
            self._audit(s, scope.org_id, actor, "api_key.update", "api_key", key_id, changes)
            return row

    async def revoke_key(self, scope: TenantScope, key_id: str, actor: str) -> ApiKeyRow | None:
        async with self.sessions.begin() as s:
            row = await s.scalar(select(ApiKeyRow).where(ApiKeyRow.id == key_id,
                                                         ApiKeyRow.organization_id == scope.org_id))
            if row is None:
                return None
            if row.revoked_at is None:
                row.revoked_at = _now()
                self._audit(s, scope.org_id, actor, "api_key.revoke", "api_key", key_id, {"prefix": row.prefix})
            return row

    async def find_key_by_prefix(self, prefix: str) -> tuple[ApiKeyRow, OrganizationRow] | None:
        """Authentication lookup (unscoped by necessity: the scope is derived from the key)."""
        async with self.sessions() as s:
            row = (await s.execute(select(ApiKeyRow, OrganizationRow)
                                   .join(OrganizationRow, OrganizationRow.id == ApiKeyRow.organization_id)
                                   .where(ApiKeyRow.prefix == prefix))).first()
            return (row[0], row[1]) if row else None

    async def touch_key(self, key_id: str, at: datetime) -> None:
        async with self.sessions.begin() as s:
            await s.execute(update(ApiKeyRow).where(ApiKeyRow.id == key_id).values(last_used_at=at))

    # ========================================================================= policies
    async def create_policy(self, scope: TenantScope, *, project_id: str, fields: dict[str, Any],
                            actor: str) -> PolicyRow:
        now = _now()
        row = PolicyRow(id=new_id("pol"), organization_id=scope.org_id, project_id=project_id, created_at=now,
                        updated_at=now, excluded_models=[], fallback="relax")
        for k, v in fields.items():
            setattr(row, k, v)
        try:
            async with self.sessions.begin() as s:
                if await s.scalar(select(ProjectRow.id).where(ProjectRow.id == project_id,
                                                              ProjectRow.organization_id == scope.org_id)) is None:
                    raise LookupError(project_id)
                s.add(row)
                await s.flush()
                self._audit(s, scope.org_id, actor, "policy.create", "policy", row.id,
                            {"project_id": project_id, **fields})
        except IntegrityError:
            raise Conflict(f"policy alias {fields.get('alias')!r} already exists in this project") from None
        return row

    async def list_policies(self, scope: TenantScope, project_id: str | None = None) -> list[PolicyRow]:
        q = select(PolicyRow).where(PolicyRow.organization_id == scope.org_id)
        if project_id is not None:
            q = q.where(PolicyRow.project_id == project_id)
        async with self.sessions() as s:
            return list(await s.scalars(q.order_by(PolicyRow.created_at)))

    async def get_policy(self, scope: TenantScope, policy_id: str) -> PolicyRow | None:
        async with self.sessions() as s:
            return await s.scalar(select(PolicyRow).where(PolicyRow.id == policy_id,
                                                          PolicyRow.organization_id == scope.org_id))

    async def find_policy(self, scope: TenantScope, alias: str) -> PolicyRow | None:
        """Resolve a model alias within the scope's project."""
        if scope.project_id is None:
            return None
        async with self.sessions() as s:
            return await s.scalar(select(PolicyRow).where(PolicyRow.organization_id == scope.org_id,
                                                          PolicyRow.project_id == scope.project_id,
                                                          PolicyRow.alias == alias))

    async def update_policy(self, scope: TenantScope, policy_id: str, changes: dict[str, Any],
                            actor: str) -> tuple[PolicyRow, dict[str, Any]] | None:
        try:
            async with self.sessions.begin() as s:
                row = await s.scalar(select(PolicyRow).where(PolicyRow.id == policy_id,
                                                             PolicyRow.organization_id == scope.org_id))
                if row is None:
                    return None
                diff = {k: {"from": getattr(row, k), "to": v} for k, v in changes.items() if getattr(row, k) != v}
                for k, v in changes.items():
                    setattr(row, k, v)
                row.updated_at = _now()
                await s.flush()
                self._audit(s, scope.org_id, actor, "policy.update", "policy", policy_id, diff)
                return row, diff
        except IntegrityError:
            raise Conflict(f"policy alias {changes.get('alias')!r} already exists in this project") from None

    async def delete_policy(self, scope: TenantScope, policy_id: str, actor: str) -> bool:
        async with self.sessions.begin() as s:
            row = await s.scalar(select(PolicyRow).where(PolicyRow.id == policy_id,
                                                         PolicyRow.organization_id == scope.org_id))
            if row is None:
                return False
            await s.delete(row)
            self._audit(s, scope.org_id, actor, "policy.delete", "policy", policy_id,
                        {"alias": row.alias, "project_id": row.project_id})
            return True

    # ============================================================ provider credentials
    async def upsert_credential(self, scope: TenantScope, *, credential_id: str, provider_id: str,
                                encrypted_secret: bytes | None, key_version: str | None, secret_hint: str | None,
                                base_url: str | None, set_base_url: bool, actor: str) -> tuple[ProviderCredentialRow, bool]:
        """Create or replace the organization's credential for ``provider_id``. Returns (row, created).

        ``credential_id`` is chosen by the caller before encrypting because it is part of the AAD;
        on replace, the caller must encrypt with the existing row's id (see ``get_credential_for``)."""
        now = _now()
        async with self.sessions.begin() as s:
            row = await s.scalar(select(ProviderCredentialRow).where(
                ProviderCredentialRow.organization_id == scope.org_id, ProviderCredentialRow.provider_id == provider_id))
            created = row is None
            if row is None:
                if encrypted_secret is None or key_version is None:
                    raise LookupError("a new credential needs a secret")
                row = ProviderCredentialRow(id=credential_id, organization_id=scope.org_id, provider_id=provider_id,
                                            encrypted_secret=encrypted_secret, key_version=key_version,
                                            secret_hint=secret_hint, base_url=base_url, status="unverified",
                                            created_at=now, updated_at=now)
                s.add(row)
            else:
                if row.id != credential_id:
                    raise Conflict("credential id mismatch")
                if encrypted_secret is not None and key_version is not None:
                    row.encrypted_secret, row.key_version, row.secret_hint = encrypted_secret, key_version, secret_hint
                    row.status, row.last_error, row.last_checked_at = "unverified", None, None
                if set_base_url:
                    row.base_url = base_url
                row.updated_at = now
            await s.flush()
            self._audit(s, scope.org_id, actor, "provider_credential.create" if created else "provider_credential.update",
                        "provider_credential", row.id,
                        {"provider": provider_id, "base_url": row.base_url, "secret_changed": encrypted_secret is not None})
            return row, created

    async def list_credentials(self, scope: TenantScope) -> list[ProviderCredentialRow]:
        async with self.sessions() as s:
            return list(await s.scalars(select(ProviderCredentialRow)
                                        .where(ProviderCredentialRow.organization_id == scope.org_id)
                                        .order_by(ProviderCredentialRow.provider_id)))

    async def get_credential_for(self, scope: TenantScope, provider_id: str) -> ProviderCredentialRow | None:
        async with self.sessions() as s:
            return await s.scalar(select(ProviderCredentialRow).where(
                ProviderCredentialRow.organization_id == scope.org_id, ProviderCredentialRow.provider_id == provider_id))

    async def delete_credential(self, scope: TenantScope, provider_id: str, actor: str) -> bool:
        async with self.sessions.begin() as s:
            row = await s.scalar(select(ProviderCredentialRow).where(
                ProviderCredentialRow.organization_id == scope.org_id, ProviderCredentialRow.provider_id == provider_id))
            if row is None:
                return False
            await s.delete(row)
            self._audit(s, scope.org_id, actor, "provider_credential.delete", "provider_credential", row.id,
                        {"provider": provider_id})
            return True

    async def set_credential_status(self, scope: TenantScope, provider_id: str, status: str,
                                    error: str | None) -> None:
        async with self.sessions.begin() as s:
            await s.execute(update(ProviderCredentialRow).where(
                ProviderCredentialRow.organization_id == scope.org_id, ProviderCredentialRow.provider_id == provider_id)
                .values(status=status, last_error=error, last_checked_at=_now()))

    async def all_credentials(self) -> list[ProviderCredentialRow]:
        """Every credential of every organization (platform key-rotation only)."""
        async with self.sessions() as s:
            return list(await s.scalars(select(ProviderCredentialRow)))

    async def replace_ciphertext(self, credential_id: str, old_blob: bytes, new_blob: bytes, key_version: str) -> bool:
        """Compare-and-swap re-encryption (platform key rotation). False if the row changed meanwhile."""
        async with self.sessions.begin() as s:
            res = await s.execute(update(ProviderCredentialRow).where(
                ProviderCredentialRow.id == credential_id, ProviderCredentialRow.encrypted_secret == old_blob)
                .values(encrypted_secret=new_blob, key_version=key_version))
            return bool(getattr(res, "rowcount", 0))

    # ============================================================================ audit
    async def list_audit(self, scope: TenantScope | None, limit: int = 100) -> list[AuditLogRow]:
        q = select(AuditLogRow)
        if scope is not None:
            q = q.where(AuditLogRow.organization_id == scope.org_id)
        async with self.sessions() as s:
            return list(await s.scalars(q.order_by(AuditLogRow.id.desc()).limit(limit)))
