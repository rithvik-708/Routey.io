"""One-off exporter: Orco-ai router artifacts -> torch-free Routy router v0.1.

Run with the Python environment that has Orco-ai's dependencies (torch, sklearn, joblib,
sentence-transformers). It READS Orco-ai's artifacts and code; it never writes inside Orco-ai (the
query encoder is created without its embedding cache). Routy itself never imports Orco-ai.

    python scripts/export_orco_router.py --orco "C:/Coding Stuff/Orco-ai" --out artifacts/router-v0.1

Writes:
    encoder.onnx, tokenizer.json   MiniLM-L6-v2 (mean pooling + L2 normalisation done in numpy)
    router.npz                     W_q, b_q, model vectors V = emb + W_g g, head weights
    preprocessor.json              token scaling, task classifier (logistic), difficulty ridge
    latency.json, cost.json, normalizer.json, routing_params.json
    model_index.json               Orco model id -> Routy model id
    manifest.json                  versions, sha256 of every file, provenance and known limits
and tests/fixtures/router_v0_1_parity.json: Orco's own predictions/decisions for fixed prompts,
which Routy's parity tests must reproduce.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ID_MAP = {
    "nemotron-3.5-lightning": "nvidia/nemotron-3.5-lightning",
    "minimax-m3.1-flash": "nvidia/minimax-m3.1-flash",
    "nemotron-3-ultra": "nvidia/nemotron-3-ultra",
    "gemini-3.1-flash-lite": "gemini/gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite": "gemini/gemini-3.5-flash-lite",
}

PARITY_PROMPTS = [
    "What is 17 * 23?",
    "Explain distributed systems in two sentences.",
    "Write a Python function that returns the n-th Fibonacci number using memoization.",
    "A train leaves at 3pm travelling 60 km/h; another leaves at 4pm at 80 km/h. When does the second catch up?",
    "Which planet is known as the Red Planet? A) Venus B) Mars C) Jupiter D) Saturn",
    "Summarise the causes of the French Revolution.",
    "Translate 'good morning, how are you?' into French.",
    "Prove that the square root of 2 is irrational.",
    "hi",
    "Write a haiku about load balancers.",
    "Given a list of integers, write code to find the longest increasing subsequence in O(n log n).",
    "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies?",
    "What are the health benefits of green tea? Answer in bullet points.",
    "Solve for x: 3x + 7 = 22",
    "Describe the difference between TCP and UDP for a beginner.",
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May?",
]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orco", required=True)
    ap.add_argument("--out", default="artifacts/router-v0.1")
    ap.add_argument("--fixture", default="tests/fixtures/router_v0_1_parity.json")
    args = ap.parse_args()
    orco = Path(args.orco).resolve()
    out = Path(args.out).resolve()
    if orco in out.parents or out == orco:
        sys.exit("refusing to write inside the Orco-ai tree")
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(orco / "src"))
    import os
    os.chdir(orco)  # Orco resolves artifact paths relative to its root (read-only use)

    import torch
    from fused_flare.features.embeddings import QueryEncoder
    from fused_flare.features.preprocessing import Preprocessor
    from fused_flare.models.predictors import FusedPredictor
    from fused_flare.routing.router import Router

    art = orco / "artifacts"
    pre: Preprocessor = Preprocessor.load(art / "preprocessor.joblib")
    pred = FusedPredictor.load(art / "router.pt", device="cpu")
    model = pred.model.eval()
    ids = pred.model_ids
    assert set(ids) == set(ID_MAP), ids

    # ------------------------------------------------------------------ predictor weights
    with torch.no_grad():
        V = model.model_vectors().cpu().numpy().astype(np.float32)
        np.savez(out / "router.npz",
                 W_q=model.W_q.weight.cpu().numpy().astype(np.float32),
                 b_q=model.W_q.bias.cpu().numpy().astype(np.float32),
                 V=V,
                 w_acc=model.head_acc.weight.cpu().numpy().reshape(-1).astype(np.float32),
                 b_acc=np.float32(model.head_acc.bias.item()),
                 w_len=model.head_len.weight.cpu().numpy().reshape(-1).astype(np.float32),
                 b_len=np.float32(model.head_len.bias.item()))
    assert model.cfg.interaction == "mf" and pred.mean_length is None

    # ------------------------------------------------------------------- preprocessing
    st, diff = pre.static, pre.difficulty
    assert st.task_mode == "predicted" and diff.policy == "predicted" and pre.use_query_features
    clf = st.clf
    pre_json = {
        "encoder": pre.encoder_name, "max_seq_length": 256,
        "tok_mean": st.tok_mean, "tok_std": st.tok_std, "tasks": st.tasks,
        "task_classifier": {"classes": [str(c) for c in clf.classes_], "coef": clf.coef_.tolist(),
                            "intercept": clf.intercept_.tolist(), "multi_class": "multinomial"},
        "difficulty": {"policy": diff.policy, "coef": diff.ridge.coef_.tolist(),
                       "intercept": float(diff.ridge.intercept_), "clip": [0.0, 1.0]},
        "query_feature_order": ["log1p_ref_tokens_std", *[f"task_prob:{t}" for t in st.tasks], "difficulty"],
    }
    (out / "preprocessor.json").write_text(json.dumps(pre_json), encoding="utf-8")
    for name, src in [("normalizer.json", "normalizer.json"), ("routing_params.json", "routing_params.json")]:
        (out / name).write_text((art / src).read_text(encoding="utf-8"), encoding="utf-8")
    lat = json.loads((art / "latency_coefs.json").read_text(encoding="utf-8"))
    (out / "latency.json").write_text(json.dumps({
        "kind": lat["kind"], "unit": "seconds",
        "fits": {ID_MAP[m]: {k: f[k] for k in ("kind", "k", "b", "floor", "n_obs")} for m, f in lat["fits"].items()},
    }, indent=1), encoding="utf-8")
    cost = json.loads((art / "cost_estimator.json").read_text(encoding="utf-8"))
    (out / "cost.json").write_text(json.dumps({
        "input_ratio": {ID_MAP[m]: r for m, r in cost["input_ratio"].items()},
        "prices_usd_per_1m_at_training": {ID_MAP[m]: p for m, p in cost["prices_usd_per_1m"].items()},
    }, indent=1), encoding="utf-8")
    (out / "model_index.json").write_text(json.dumps({"models": [ID_MAP[m] for m in ids],
                                                      "orco_ids": ids}, indent=1), encoding="utf-8")

    # ------------------------------------------------------------------------- encoder
    enc = QueryEncoder(pre.encoder_name, device="cpu", cache_path=None)   # no cache: never writes to Orco
    st_model = enc.model
    hf = st_model[0].auto_model.eval()
    tok = st_model.tokenizer
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    sample = tok(["hello world"], return_tensors="pt", padding=True)

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.m(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).last_hidden_state

    torch.onnx.export(Wrapper(hf), (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"]),
                      str(out / "encoder.onnx"), input_names=["input_ids", "attention_mask", "token_type_ids"],
                      output_names=["last_hidden_state"], opset_version=17, dynamo=False,
                      dynamic_axes={n: {0: "batch", 1: "seq"} for n in
                                    ["input_ids", "attention_mask", "token_type_ids", "last_hidden_state"]})

    # ---------------------------------------------------------------- parity fixture
    from fused_flare.core.registry import ModelRegistry

    router = Router.from_artifacts(art, registry=ModelRegistry.load(), device="cpu", encoder=enc)
    emb = enc.encode(PARITY_PROMPTS)
    ref = enc.count_tokens(PARITY_PROMPTS)
    qfeat = pre.query_inputs(emb, ref)
    p, length = pred.predict(emb, qfeat)
    from fused_flare.routing.router import resource_predictions
    from fused_flare.routing.strategies import select

    cp = resource_predictions(ids, p, length, ref, router.latency, router.cost)
    cases = []
    for i, text in enumerate(PARITY_PROMPTS):
        decisions = {}
        for mode in ("acc", "efficient", "balance"):
            d = select(mode, cp.p_correct[i], cp.latency[i], cp.cost[i], router.norm, router.params, ids)
            decisions[mode] = {"selected": ID_MAP[ids[d.index]], "fallback_used": d.fallback_used,
                               "pareto": [ID_MAP[ids[j]] for j in d.pareto]}
        cases.append({"prompt": text, "ref_tokens": float(ref[i]), "embedding_head": emb[i, :8].tolist(),
                      "query_features": qfeat[i].tolist(), "p_correct": cp.p_correct[i].tolist(),
                      "length": cp.length[i].tolist(), "latency_s": cp.latency[i].tolist(),
                      "cost_usd": cp.cost[i].tolist(), "decisions": decisions})
    fixture = Path(args.fixture)
    if not fixture.is_absolute():
        fixture = (Path(__file__).resolve().parents[1] / fixture)
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_text(json.dumps({"models": [ID_MAP[m] for m in ids], "cases": cases}, indent=1),
                       encoding="utf-8")

    report = json.loads((art / "training_report.json").read_text(encoding="utf-8"))
    files = sorted(p.name for p in out.iterdir() if p.name != "manifest.json")
    manifest = {
        "router_version": "v0.1", "created_at": datetime.now(UTC).isoformat(),
        "source": "Orco-ai Fused MF + FLARE (inference port; weights unchanged)",
        "orco_run_id": json.loads((art / "model_metadata.json").read_text(encoding="utf-8")).get("run_id"),
        "models": [ID_MAP[m] for m in ids], "query_dim": int(model.cfg.query_dim),
        "latent_dim": int(model.cfg.latent_dim),
        "training_data": "200 prompts (GSM8K, MMLU, ARC, MBPP, open-ended) x 5 models",
        "orco_test_metrics": report.get("test", report.get("metrics")),
        "limitations": ["5 candidate models only", "200 training prompts", "no uncertainty calibration (ECE) measured",
                        "latency fits from one profiling run on one network"],
        "files": {f: sha256(out / f) for f in files},
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    print(f"exported router v0.1 to {out} ({len(files)} files) and parity fixture {fixture}")


if __name__ == "__main__":
    main()
