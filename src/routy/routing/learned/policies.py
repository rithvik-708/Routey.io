"""FLARE selection over per-candidate predictions for one request (port of Orco-ai strategies).

    acc        argmax p̂.
    efficient  filter p̂ >= τ, Pareto over (T̂, Ĉ), minimise α·T̃ + β·C̃.
    balance    filter p̂ >= τ, Pareto over (T̂, Ĉ, 1−p̂), minimise α·T̃ + β·C̃ + ω·(1−p̂).

No candidate reaching τ (the low-confidence guard): ``relax`` picks the best p̂, or ``escalate``
routes to a fixed model. Both are recorded as ``fallback_reason``. Deterministic: no LLM, no
randomness, ties broken by higher p̂, then lower cost, then lower index.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

MODES = ("acc", "efficient", "balance")


@dataclass
class Normalizer:
    scale: str = "minmax"
    lat_lo: float = 0.0
    lat_hi: float = 1.0
    cost_lo: float = 0.0
    cost_hi: float = 1.0
    cost_unit: float = 1e-6
    lo_pct: float = 0.0
    hi_pct: float = 95.0

    def _f_lat(self, x: Any) -> np.ndarray:
        x = np.asarray(x, float)
        return np.log1p(x) if self.scale == "log_minmax" else x

    def _f_cost(self, x: Any) -> np.ndarray:
        x = np.asarray(x, float)
        return np.log1p(x / self.cost_unit) if self.scale == "log_minmax" else x

    def latency(self, x: Any) -> np.ndarray:
        return (self._f_lat(x) - self.lat_lo) / (self.lat_hi - self.lat_lo)

    def cost(self, x: Any) -> np.ndarray:
        return (self._f_cost(x) - self.cost_lo) / (self.cost_hi - self.cost_lo)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Normalizer:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class RoutingParams:
    tau: float = 0.5
    efficient_alpha: float = 0.55
    efficient_beta: float = 0.45
    balance_alpha: float = 0.40
    balance_beta: float = 0.25
    balance_omega: float = 0.35
    fallback: str = "relax"              # relax | escalate
    escalation_model: str | None = None
    use_pareto: bool = True
    use_filter: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RoutingParams:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Decision:
    index: int
    mode: str
    eligible: list[int] = field(default_factory=list)
    pareto: list[int] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    fallback_used: bool = False
    fallback_reason: str | None = None


def pareto_mask(points: np.ndarray) -> np.ndarray:
    """Non-dominated rows of an (n, k) array, all objectives minimised; NaN rows are dominated."""
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=bool)
    valid = ~np.isnan(pts).any(axis=1)
    keep = valid.copy()
    others = pts[valid]
    for i in np.where(valid)[0]:
        if (np.all(others <= pts[i], axis=1) & np.any(others < pts[i], axis=1)).any():
            keep[i] = False
    return keep


def _argmin_tiebreak(scores: np.ndarray, cand: np.ndarray, p: np.ndarray, cost: np.ndarray) -> int:
    order = sorted(cand.tolist(), key=lambda i: (round(float(scores[i]), 12), -float(p[i]), float(cost[i]), i))
    return int(order[0])


def accuracy_filter(p: np.ndarray, params: RoutingParams,
                    model_ids: list[str] | None = None) -> tuple[np.ndarray, bool, str | None]:
    n = len(p)
    if not params.use_filter:
        return np.ones(n, dtype=bool), False, None
    elig = p >= params.tau
    if elig.any():
        return elig, False, None
    if params.fallback == "escalate" and params.escalation_model and model_ids and params.escalation_model in model_ids:
        m = np.zeros(n, dtype=bool)
        m[model_ids.index(params.escalation_model)] = True
        return m, True, f"no candidate with p>={params.tau}; escalated to {params.escalation_model}"
    best = float(np.max(p))
    return np.isclose(p, best), True, f"no candidate with p>={params.tau}; relaxed threshold to best p={best:.3f}"


def select(mode: str, p: Any, lat: Any, cost: Any, norm: Normalizer, params: RoutingParams,
           model_ids: list[str] | None = None) -> Decision:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    p, lat, cost = (np.asarray(a, float) for a in (p, lat, cost))
    n = len(p)
    if mode == "acc":
        idx = _argmin_tiebreak(-p, np.arange(n), p, cost)
        return Decision(idx, mode, eligible=list(range(n)), pareto=list(range(n)), scores=(-p).tolist())
    elig, fb, reason = accuracy_filter(p, params, model_ids)
    cand = np.where(elig)[0]
    lt, ct = norm.latency(lat), norm.cost(cost)
    if mode == "efficient":
        scores = params.efficient_alpha * lt + params.efficient_beta * ct
        objs = np.stack([lat, cost], axis=1)
    else:
        scores = params.balance_alpha * lt + params.balance_beta * ct + params.balance_omega * (1 - p)
        objs = np.stack([lat, cost, 1 - p], axis=1)
    if params.use_pareto and len(cand) > 1:
        pm = pareto_mask(objs[cand])
        front = cand[pm] if pm.any() else cand
    else:
        front = cand
    idx = _argmin_tiebreak(scores, front, p, cost)
    return Decision(idx, mode, eligible=cand.tolist(), pareto=front.tolist(), scores=scores.tolist(),
                    fallback_used=fb, fallback_reason=reason)
