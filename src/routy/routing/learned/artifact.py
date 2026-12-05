"""Router artifact: versioned, integrity-checked files produced by an exporter or the training pipeline.

Everything is plain JSON/NPZ/ONNX: nothing is unpickled, so loading an artifact cannot execute code.
Every file's SHA-256 must match ``manifest.json`` before the router is enabled.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .policies import Normalizer, RoutingParams

log = logging.getLogger(__name__)

REQUIRED = ("router.npz", "preprocessor.json", "latency.json", "cost.json", "normalizer.json",
            "routing_params.json", "model_index.json", "tokenizer.json", "encoder.onnx")


class ArtifactError(RuntimeError):
    pass


@dataclass
class LatencyFit:
    kind: str
    k: float
    b: float
    floor: float
    n_obs: int = 0

    def predict(self, length: np.ndarray) -> np.ndarray:
        x = np.log1p(length) if self.kind == "log" else length
        return np.maximum(self.k * x + self.b, max(self.floor, 0.0))


@dataclass
class RouterArtifact:
    path: Path
    version: str
    manifest: dict[str, Any]
    models: list[str]                 # Routy model ids, in model-vector row order
    W_q: np.ndarray
    b_q: np.ndarray
    V: np.ndarray
    w_acc: np.ndarray
    b_acc: float
    w_len: np.ndarray
    b_len: float
    pre: dict[str, Any]
    latency: dict[str, LatencyFit]
    input_ratio: dict[str, float]
    training_prices: dict[str, tuple[float, float]]
    normalizer: Normalizer
    params: RoutingParams

    @classmethod
    def load(cls, path: str | Path, *, verify: bool = True) -> RouterArtifact:
        p = Path(path)
        missing = [f for f in REQUIRED if not (p / f).exists()]
        if missing:
            raise ArtifactError(f"router artifact {p} is missing {missing}")
        manifest = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        if verify:
            for name, digest in manifest.get("files", {}).items():
                actual = hashlib.sha256((p / name).read_bytes()).hexdigest()
                if actual != digest:
                    raise ArtifactError(f"router artifact file {name} does not match its manifest checksum")
        z = np.load(p / "router.npz", allow_pickle=False)
        rd = lambda n: json.loads((p / n).read_text(encoding="utf-8"))  # noqa: E731
        lat = rd("latency.json")
        cost = rd("cost.json")
        return cls(path=p, version=manifest.get("router_version", "unknown"), manifest=manifest,
                   models=rd("model_index.json")["models"], W_q=z["W_q"], b_q=z["b_q"], V=z["V"],
                   w_acc=z["w_acc"], b_acc=float(z["b_acc"]), w_len=z["w_len"], b_len=float(z["b_len"]),
                   pre=rd("preprocessor.json"),
                   latency={m: LatencyFit(f["kind"], f["k"], f["b"], f["floor"], f.get("n_obs", 0))
                            for m, f in lat["fits"].items()},
                   input_ratio=cost["input_ratio"],
                   training_prices={m: (v[0], v[1]) for m, v in cost.get("prices_usd_per_1m_at_training", {}).items()},
                   normalizer=Normalizer.from_dict(rd("normalizer.json")),
                   params=RoutingParams.from_dict(rd("routing_params.json")))
