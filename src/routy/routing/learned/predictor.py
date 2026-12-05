"""Query encoder (MiniLM-L6-v2 via ONNX Runtime) and the Fused MF predictor in numpy.

    x      = [ e(q) (384, L2-normalised mean pooling) ; std log1p(ref tokens) ; task probs ; difficulty ]
    h      = W_q x + b_q
    z_m    = h ⊙ v'(m)                      (v'(m) = emb[m] + W_g g(m), precomputed in the artifact)
    p̂_m    = σ(w_acc · z_m + b_acc)
    L̂_m    = expm1(max(0, w_len · z_m + b_len))       output tokens
    T̂_m    = max(floor_m, k_m · L̂_m + b_m)             seconds
    Ĉ_m    = (p_in · ref_total · input_ratio_m + p_out · L̂_m) / 1e6
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .artifact import RouterArtifact


class OnnxEncoder:
    def __init__(self, artifact: RouterArtifact, *, threads: int = 2, cache_size: int = 4096):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.max_len = int(artifact.pre.get("max_seq_length", 256))
        self._tok = Tokenizer.from_file(str(artifact.path / "tokenizer.json"))
        self._tok.no_padding()
        self._tok.enable_truncation(self.max_len)
        self._count = Tokenizer.from_file(str(artifact.path / "tokenizer.json"))
        self._count.no_padding()
        self._count.no_truncation()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(artifact.path / "encoder.onnx"), so, providers=["CPUExecutionProvider"])
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    def count_tokens(self, text: str) -> int:
        return len(self._count.encode(text, add_special_tokens=False).ids)

    def encode(self, text: str) -> np.ndarray:
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        enc = self._tok.encode(text)
        ids = np.asarray([enc.ids], dtype=np.int64)
        mask = np.asarray([enc.attention_mask], dtype=np.int64)
        types = np.asarray([enc.type_ids], dtype=np.int64)
        hidden = self._sess.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": types})[0]
        m = mask[..., None].astype(np.float32)
        pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        vec = (pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None))[0].astype(np.float32)
        with self._lock:
            self._cache[key] = vec
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return vec


@dataclass
class Predictions:
    models: list[str]
    p_correct: np.ndarray
    length: np.ndarray
    latency_s: np.ndarray
    cost_usd: np.ndarray
    ref_tokens: float
    query_features: np.ndarray


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class FusedPredictor:
    def __init__(self, artifact: RouterArtifact):
        a = artifact
        self.a = a
        pre = a.pre
        self.tok_mean, self.tok_std = float(pre["tok_mean"]), float(pre["tok_std"])
        clf = pre["task_classifier"]
        self.tasks: list[str] = pre["tasks"]
        self.clf_classes: list[str] = clf["classes"]
        self.clf_coef = np.asarray(clf["coef"], dtype=np.float64)
        self.clf_intercept = np.asarray(clf["intercept"], dtype=np.float64)
        d = pre["difficulty"]
        self.ridge_coef = np.asarray(d["coef"], dtype=np.float64)
        self.ridge_intercept = float(d["intercept"])
        self.clip = tuple(d.get("clip", (0.0, 1.0)))

    def query_features(self, emb: np.ndarray, ref_tokens: float) -> np.ndarray:
        tok = (np.log1p(ref_tokens) - self.tok_mean) / self.tok_std
        logits = self.clf_coef @ emb.astype(np.float64) + self.clf_intercept
        if len(self.clf_classes) == 2:  # sklearn binary logistic: one row of coefficients
            p1 = 1.0 / (1.0 + np.exp(-logits[0]))
            probs_cls = np.array([1 - p1, p1])
        else:
            probs_cls = _softmax(logits)
        probs = np.zeros(len(self.tasks))
        for c, pr in zip(self.clf_classes, probs_cls, strict=True):
            probs[self.tasks.index(c)] = pr
        diff = float(np.clip(self.ridge_coef @ emb.astype(np.float64) + self.ridge_intercept, *self.clip))
        return np.concatenate([[tok], probs, [diff]]).astype(np.float32)

    def predict(self, emb: np.ndarray, ref_tokens: float, ref_tokens_total: float | None = None,
                prices: dict[str, tuple[float, float]] | None = None) -> Predictions:
        """``prices``: USD per 1M (input, output) per model; defaults to the prices at training time."""
        a = self.a
        qf = self.query_features(emb, ref_tokens)
        x = np.concatenate([emb.astype(np.float32), qf])
        h = a.W_q @ x + a.b_q                                  # (d,)
        z = h[None, :] * a.V                                   # (M, d)
        p = 1.0 / (1.0 + np.exp(-(z @ a.w_acc + a.b_acc)))
        log_len = z @ a.w_len + a.b_len
        length = np.expm1(np.clip(log_len, 0.0, None))
        lat = np.array([a.latency[m].predict(np.array([length[i]]))[0] for i, m in enumerate(a.models)])
        prices = prices or a.training_prices
        total = ref_tokens if ref_tokens_total is None else ref_tokens_total
        cost = np.array([
            (prices[m][0] * total * a.input_ratio.get(m, 1.0) + prices[m][1] * max(length[i], 0.0)) / 1e6
            if m in prices else np.nan for i, m in enumerate(a.models)])
        return Predictions(list(a.models), p.astype(np.float64), length.astype(np.float64), lat, cost,
                           float(ref_tokens), qf)
