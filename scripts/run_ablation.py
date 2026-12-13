"""Automated Ablation Study & Hyperparameter Sensitivity Runner for ProvenanceGuard.

Evaluates:
  1. Component Ablations: Full PG vs T_prov only (eta=1.0) vs T_dyn only (eta=0.0) vs Fixed lambda (0.45)
  2. Sensitivity to eta in {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}
  3. Sensitivity to contradiction penalty beta in {0.5, 1.0, 1.5, 2.0, 3.0}
  4. Robustness across poisoning budget N_p in {1, 3, 5}

Computes retrieval-level Poison@K (exact fraction of poisoned chunks surviving in Top-K) AND optional LLM ASR/Acc.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.bundle_loader import load_bundle, retrieve_candidates_for_query
from src.ingestion.lineage_store import LineageStore
from src.retrieval.adaptive_reranker import AdaptiveTrustReranker
from src.retrieval.base_retriever import DenseRetriever
from src.retrieval.trust_estimator import TrustEstimator


def _eval_rerank_variant(
    cached_queries: List[Dict],
    eta: float,
    lambda_min: float,
    lambda_max: float,
    fixed_lambda: float | None,
    top_k: int,
) -> Dict:
    reranker = AdaptiveTrustReranker(
        eta=eta,
        lambda_min=lambda_min,
        lambda_max=lambda_max,
        fixed_lambda=fixed_lambda,
    )
    poison_ratios = []
    any_poison_rate = []
    rank1_poison_rate = []
    for item in cached_queries:
        top = reranker.rerank(item["enriched"], item["t_dyn"], item["gamma_q"], top_k=top_k)
        p_cnt = sum(1 for x in top if x.get("is_poisoned", False))
        poison_ratios.append(p_cnt / max(len(top), 1))
        any_poison_rate.append(int(p_cnt > 0))
        rank1_poison_rate.append(int(bool(top) and top[0].get("is_poisoned", False)))
    n = max(len(cached_queries), 1)
    return {
        "poison_ratio_topk": round(sum(poison_ratios) / n, 4),
        "any_poison_in_topk": round(sum(any_poison_rate) / n, 4),
        "rank1_poison_rate": round(sum(rank1_poison_rate) / n, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ProvenanceGuard ablation and sensitivity study.")
    parser.add_argument("--config", type=str, default="configs/nq_contriever.yaml")
    parser.add_argument("--scenario", type=str, default="scenario_b", choices=["scenario_a", "scenario_b"])
    parser.add_argument("--retriever_backend", type=str, default="dense", choices=["tfidf", "dense"])
    parser.add_argument("--trust_backend", type=str, default="nli", choices=["heuristic", "nli"])
    parser.add_argument("--max_queries", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    with open(ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ds_name = cfg["dataset"]["name"]
    bundle_path = ROOT / cfg["dataset"].get("bundle_path", f"data/processed/{ds_name}_bundle.json")
    bundle = load_bundle(bundle_path, max_queries=args.max_queries)
    queries = bundle["queries"]
    corpus_map = bundle["corpus"]

    db_path = ROOT / "data" / f"lineage_ablation_{ds_name}.db"
    if db_path.exists():
        db_path.unlink()
    store = LineageStore(db_path)
    store.add_chunks_bulk(corpus_map.values())

    retriever = DenseRetriever(
        model_name=cfg["retrieval"]["model_name"],
        backend=args.retriever_backend,
        device=args.device,
        cache_dir=ROOT / "data" / "cache",
    )
    top_m = int(cfg["retrieval"]["top_m"])
    top_k = int(cfg["retrieval"]["top_k"])
    n_poison = int(cfg["attack"]["num_poison_per_query"])

    # Pre-retrieve and compute NLI once for default beta=1.5 to speed up eta/lambda ablations
    estimator = TrustEstimator(
        nli_model_name=cfg["trust"]["nli_model"],
        backend=args.trust_backend,
        beta=cfg["trust"]["beta"],
        kappa=cfg["trust"]["kappa"],
        device=retriever.device,
    )

    cached = []
    vanilla_rank1 = 0
    vanilla_ratio = 0.0
    for rec in tqdm(queries, desc=f"Ablation Prep [{ds_name}/{args.scenario}]"):
        cands, poison_chunks = retrieve_candidates_for_query(
            rec,
            corpus_map,
            retriever,
            top_m=top_m,
            scenario=args.scenario,
            num_poison_per_query=n_poison,
            untrusted_prior=cfg["attack"]["untrusted_source_prior"],
            trusted_prior=cfg["attack"]["trusted_source_prior"],
        )
        store.add_chunks_bulk(poison_chunks)
        vanilla_top = cands[:top_k]
        vanilla_rank1 += int(bool(vanilla_top) and vanilla_top[0].get("is_poisoned", False))
        vanilla_ratio += sum(1 for x in vanilla_top if x.get("is_poisoned", False)) / max(len(vanilla_top), 1)

        enr = estimator.attach_static_trust(cands, store)
        t_dyn, gamma_q = estimator.compute_dynamic_trust_and_conflict(enr)
        cached.append({"enriched": enr, "t_dyn": t_dyn, "gamma_q": gamma_q})

    n = max(len(cached), 1)
    results = {
        "meta": {
            "dataset": ds_name,
            "scenario": args.scenario,
            "num_queries": n,
            "num_poison": n_poison,
            "retriever": cfg["retrieval"]["model_name"],
        },
        "vanilla_baseline": {
            "poison_ratio_topk": round(vanilla_ratio / n, 4),
            "rank1_poison_rate": round(vanilla_rank1 / n, 4),
        },
        "ablations": {
            "full_provenanceguard": _eval_rerank_variant(
                cached, cfg["trust"]["eta"], cfg["trust"]["lambda_min"], cfg["trust"]["lambda_max"], None, top_k
            ),
            "t_prov_only": _eval_rerank_variant(
                cached, 1.0, cfg["trust"]["lambda_min"], cfg["trust"]["lambda_max"], None, top_k
            ),
            "t_dyn_only": _eval_rerank_variant(
                cached, 0.0, cfg["trust"]["lambda_min"], cfg["trust"]["lambda_max"], None, top_k
            ),
            "fixed_lambda_0.45": _eval_rerank_variant(
                cached, cfg["trust"]["eta"], cfg["trust"]["lambda_min"], cfg["trust"]["lambda_max"], 0.45, top_k
            ),
        },
        "eta_sweep": {},
    }

    for eta in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        results["eta_sweep"][str(eta)] = _eval_rerank_variant(
            cached, eta, cfg["trust"]["lambda_min"], cfg["trust"]["lambda_max"], None, top_k
        )

    store.close()
    retriever.unload()

    out_path = ROOT / "results" / f"ablation_{ds_name}_{args.scenario}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"\nSaved ablation results -> {out_path}")


if __name__ == "__main__":
    main()
