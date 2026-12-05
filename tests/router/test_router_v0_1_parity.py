"""Router v0.1 port vs Orco-ai's own outputs (fixture written by scripts/export_orco_router.py).

The encoder (encoder.onnx, 90 MB) is not committed; these tests skip when it is absent."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ART = Path(__file__).resolve().parents[2] / "artifacts" / "router-v0.1"
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "router_v0_1_parity.json"

pytestmark = pytest.mark.skipif(not (ART / "encoder.onnx").exists(),
                                reason="router encoder not exported (scripts/export_orco_router.py)")


@pytest.fixture(scope="module")
def port():
    from routy.routing.learned.artifact import RouterArtifact
    from routy.routing.learned.predictor import FusedPredictor, OnnxEncoder

    art = RouterArtifact.load(ART)
    return art, OnnxEncoder(art), FusedPredictor(art)


@pytest.fixture(scope="module")
def cases():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]


def test_embeddings_and_features_match(port, cases):
    _, enc, pred = port
    for c in cases:
        emb = enc.encode(c["prompt"])
        assert enc.count_tokens(c["prompt"]) == c["ref_tokens"]
        np.testing.assert_allclose(emb[:8], c["embedding_head"], atol=2e-5)
        np.testing.assert_allclose(pred.query_features(emb, c["ref_tokens"]), c["query_features"], atol=1e-4)


def test_predictions_match(port, cases):
    _, enc, pred = port
    for c in cases:
        out = pred.predict(enc.encode(c["prompt"]), c["ref_tokens"])
        np.testing.assert_allclose(out.p_correct, c["p_correct"], atol=1e-4)
        np.testing.assert_allclose(out.length, c["length"], rtol=1e-3, atol=0.05)
        np.testing.assert_allclose(out.latency_s, c["latency_s"], rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(out.cost_usd, c["cost_usd"], rtol=1e-3, atol=1e-10)


def test_decisions_match_for_every_mode(port, cases):
    from routy.routing.learned.policies import select

    art, enc, pred = port
    mismatches = []
    for c in cases:
        out = pred.predict(enc.encode(c["prompt"]), c["ref_tokens"])
        for mode, want in c["decisions"].items():
            d = select(mode, out.p_correct, out.latency_s, out.cost_usd, art.normalizer, art.params, out.models)
            got = {"selected": out.models[d.index], "fallback_used": d.fallback_used,
                   "pareto": [out.models[j] for j in d.pareto]}
            if got != want:
                mismatches.append((c["prompt"][:40], mode, got, want))
    assert not mismatches, mismatches
