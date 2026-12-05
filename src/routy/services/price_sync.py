"""Price sync from the OpenRouter public model catalogue.

* Only models served through an ``openrouter`` provider are synced (their ``provider_model_id`` is the
  OpenRouter id), so a synced price is the price Routy actually pays for that model.
* A change is stored as a new price version (``origin=sync``) effective today; history is kept.
* Admin-set prices are never overwritten: models whose current price came from the admin API are skipped.
* Every other model's price age is reported; prices older than ``stale_days`` are flagged stale.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import httpx

from ..db.repository import Repository
from ..registry.models import ModelRegistry
from ..registry.schemas import PriceVersion, ProviderType
from .jobs import JobContext, JobError

CATALOGUE_URL = "https://openrouter.ai/api/v1/models"


def _per_1m(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f * 1_000_000, 6) if f >= 0 else None


async def fetch_catalogue(http: httpx.AsyncClient, url: str = CATALOGUE_URL) -> dict[str, tuple[float, float]]:
    try:
        r = await http.get(url, timeout=30.0, headers={"Accept": "application/json"})
    except httpx.HTTPError as e:
        raise JobError(f"could not reach the price catalogue ({type(e).__name__})") from None
    if r.status_code != 200:
        raise JobError(f"price catalogue returned HTTP {r.status_code}")
    try:
        data = r.json().get("data", [])
    except ValueError:
        raise JobError("price catalogue returned invalid JSON") from None
    out: dict[str, tuple[float, float]] = {}
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        pr = item.get("pricing") or {}
        pin, pout = _per_1m(pr.get("prompt")), _per_1m(pr.get("completion"))
        if pin is not None and pout is not None:
            out[item["id"]] = (pin, pout)
    return out


async def sync_prices(ctx: JobContext, params: dict[str, Any], *, http: httpx.AsyncClient,
                      registry: ModelRegistry, repo: Repository, provider_type: Any,
                      url: str = CATALOGUE_URL) -> dict[str, Any]:
    stale_days = int(params.get("stale_days", 90))
    dry_run = bool(params.get("dry_run", False))
    catalogue = await fetch_catalogue(http, url)
    await ctx.progress(0.3)
    now = datetime.now(UTC)
    today = now.date()
    updated, unchanged, skipped_admin, missing = [], [], [], []
    for m in registry.all():
        if provider_type(m.provider) != ProviderType.OPENROUTER:
            continue
        new = catalogue.get(m.provider_model_id)
        if new is None:
            missing.append(m.id)
            continue
        cur = registry.price_at(m.id, now)
        if cur is not None and (cur.input_per_1m_tokens, cur.output_per_1m_tokens) == new:
            unchanged.append(m.id)
            continue
        if await repo.price_origin(m.id, now) == "admin":
            skipped_admin.append(m.id)
            continue
        change = {"model": m.id, "from": None if cur is None else [cur.input_per_1m_tokens, cur.output_per_1m_tokens],
                  "to": list(new)}
        if not dry_run:
            pv = PriceVersion(input_per_1m_tokens=new[0], output_per_1m_tokens=new[1], effective_from=today,
                              source=f"openrouter catalogue {today.isoformat()}")
            if not await repo.add_synced_price(m.id, pv):
                skipped_admin.append(m.id)
                continue
            registry.put_price(m.id, pv)
        updated.append(change)
    await ctx.progress(0.8)
    stale, unpriced = [], []
    for m in registry.all():
        cur = registry.price_at(m.id, now)
        if cur is None or cur.input_per_1m_tokens is None:
            unpriced.append(m.id)
        elif (today - cur.effective_from).days > stale_days and cur.effective_from != date(1970, 1, 1):
            stale.append({"model": m.id, "effective_from": cur.effective_from.isoformat(),
                          "age_days": (today - cur.effective_from).days})
        elif cur.effective_from == date(1970, 1, 1):
            stale.append({"model": m.id, "effective_from": None, "age_days": None})
    return {"source": url, "catalogue_models": len(catalogue), "dry_run": dry_run, "updated": updated,
            "unchanged": unchanged, "skipped_admin_price": skipped_admin, "missing_in_catalogue": missing,
            "stale": stale, "unpriced": unpriced, "stale_days": stale_days}
