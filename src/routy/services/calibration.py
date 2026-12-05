"""Latency recalibration from production telemetry.

For each router model, refit T = max(floor, k*x + b) (x = log1p(output tokens) or output tokens, same
form as the artifact) on clean requests: successful, provider-reported usage, first attempt, no
fallback. ``latency_ms`` is whole-request time, which is what the router's latency prediction means.

* Robust: Huber IRLS (delta = 1.345 * MAD), so a few slow outliers do not drag the fit.
* Honest acceptance: the newest 20% of samples are held out. A fit is activated only if its holdout MAE
  beats the fit currently in use (an earlier calibration or the artifact's), k >= 0, and there are at
  least ``min_samples`` samples. Rejected fits are stored inactive, with the reason.
* Versioned per (organization, model); rollback re-activates an earlier version, and deactivating all
  versions reverts to the artifact fit. The artifact itself is never modified.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from ..db.jobs import JobRepository
from ..db.repository import Repository
from ..routing.learned.artifact import LatencyFit
from .jobs import JobContext, JobError


def huber_line(x: np.ndarray, y: np.ndarray, iters: int = 30) -> tuple[float, float]:
    A = np.stack([x, np.ones_like(x)], axis=1)
    w = np.ones_like(y)
    coef = np.zeros(2)
    for _ in range(iters):
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
        r = y - A @ coef
        mad = float(np.median(np.abs(r - np.median(r)))) / 0.6745
        delta = 1.345 * max(mad, 1e-6)
        w_new = np.minimum(1.0, delta / np.maximum(np.abs(r), 1e-12))
        if np.allclose(w_new, w, atol=1e-6):
            break
        w = w_new
    return float(coef[0]), float(coef[1])


def fit_latency(kind: str, tokens: np.ndarray, seconds: np.ndarray) -> LatencyFit:
    x = np.log1p(tokens) if kind == "log" else tokens.astype(float)
    k, b = huber_line(x, seconds)
    floor = float(max(0.0, np.percentile(seconds, 5)))
    return LatencyFit(kind, k, b, floor, n_obs=len(seconds))


def mae(fit: LatencyFit, tokens: np.ndarray, seconds: np.ndarray) -> float:
    return float(np.mean(np.abs(fit.predict(tokens.astype(float)) - seconds)))


async def recalibrate(ctx: JobContext, params: dict[str, Any], *, repo: Repository, jobs: JobRepository,
                      engine: Any) -> dict[str, Any]:
    if engine is None:
        raise JobError("learned routing is not enabled (no router artifact loaded)")
    art = engine.artifact
    models = [params["model_id"]] if params.get("model_id") else list(art.models)
    unknown = [m for m in models if m not in art.models]
    if unknown:
        raise JobError(f"not a router model: {unknown}")
    min_samples = int(params.get("min_samples", 50))
    days = int(params.get("days", 30))
    since = datetime.now(UTC) - timedelta(days=days)
    samples = await repo.latency_samples(ctx.org_id, models, since)
    await ctx.progress(0.4)
    by_model: dict[str, list[tuple[datetime, int, float]]] = defaultdict(list)
    for mid, tokens, lat_ms, at in samples:
        by_model[mid].append((at, tokens, lat_ms / 1000.0))
    active = await jobs.active_fits(ctx.org_id, art.version)
    results = []
    for mid in models:
        rows = sorted(by_model.get(mid, []))
        base = art.latency[mid]
        cur = active.get(mid)
        current = LatencyFit(cur.kind, cur.k, cur.b, cur.floor) if cur is not None else base
        entry: dict[str, Any] = {"model_id": mid, "samples": len(rows),
                                 "current": f"calibration v{cur.version}" if cur is not None else "artifact"}
        if len(rows) < min_samples:
            entry.update(status="insufficient_data", note=f"{len(rows)} clean samples < min_samples={min_samples}")
            results.append(entry)
            continue
        cut = max(1, int(len(rows) * 0.8))
        tr, ho = rows[:cut], rows[cut:] or rows[-1:]
        t_tr = np.array([r[1] for r in tr], float)
        y_tr = np.array([r[2] for r in tr], float)
        t_ho = np.array([r[1] for r in ho], float)
        y_ho = np.array([r[2] for r in ho], float)
        new = fit_latency(base.kind, t_tr, y_tr)
        before, after = mae(current, t_ho, y_ho), mae(new, t_ho, y_ho)
        ok = new.k >= 0 and after < before
        note = ("activated: holdout MAE improved" if ok else
                "not activated: " + ("negative slope" if new.k < 0 else "holdout MAE did not improve"))
        if not params.get("dry_run"):
            row = await jobs.add_calibration(ctx.org_id, {
                "model_id": mid, "router_version": art.version, "kind": new.kind, "k": new.k, "b": new.b,
                "floor": new.floor, "n_obs": len(tr), "mae_s_before": round(before, 4),
                "mae_s_after": round(after, 4), "note": note}, activate=ok, actor=ctx.actor)
            entry["calibration_id"] = row.id
            entry["version"] = row.version
        entry.update(status="activated" if ok else "rejected", k=round(new.k, 6), b=round(new.b, 6),
                     floor_s=round(new.floor, 4), holdout=len(ho), mae_s_before=round(before, 4),
                     mae_s_after=round(after, 4), note=note)
        results.append(entry)
    return {"router_version": art.version, "scope": ctx.org_id or "platform", "days": days,
            "min_samples": min_samples, "dry_run": bool(params.get("dry_run")), "models": results}
