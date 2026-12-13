"""Full Evaluation Runner for ProvenanceGuard (supports YAML config + JSON result export)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attacks.poisoned_rag_adapter import build_smoke_benchmark, inject_poisoned_chunks, load_poisoned_rag_json
from src.defenses.baselines import deduplicate_by_source, vanilla_rag_select
from src.ingestion.lineage_store import LineageStore
from src.llm.generator import RAGGenerator
from src.retrieval.adaptive_reranker import AdaptiveTrustReranker
from src.retrieval.base_retriever import DenseRetriever
from src.retrieval.trust_estimator import TrustEstimator


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ProvenanceGuard evaluation.")
    parser.add_argument("--config", type=str, default="configs/nq_contriever.yaml")
    parser.add_argument("--retriever_backend", type=str, default="tfidf", choices=["tfidf", "dense"])
    parser.add_argument("--trust_backend", type=str, default="heuristic", choices=["heuristic", "nli"])
    parser.add_argument("--output", type=str, default="results/eval_summary.json")
    args = parser.parse_args()

    with open(ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    poisoned_file = ROOT / cfg["dataset"]["poisoned_path"]
    if poisoned_file.exists():
        attack_records = load_poisoned_rag_json(poisoned_file)[: cfg["dataset"]["max_queries"]]
        clean_corpus = []  # Hook: load BEIR corpus from cfg["dataset"]["beir_dir"]
    else:
        print(f"[Info] {poisoned_file} not found -> falling back to built-in smoke benchmark.")
        clean_corpus, attack_records = build_smoke_benchmark()

    corpus = inject_poisoned_chunks(
        clean_corpus,
        attack_records,
        scenario=cfg["attack"]["scenario"],
        num_poison_per_query=cfg["attack"]["num_poison_per_query"],
        untrusted_prior=cfg["attack"]["untrusted_source_prior"],
        trusted_prior=cfg["attack"]["trusted_source_prior"],
    )

    store = LineageStore(ROOT / "data/lineage.db")
    store.add_chunks_bulk(corpus)

    retriever = DenseRetriever(
        model_name=cfg["retrieval"]["model_name"],
        backend=args.retriever_backend,
    )
    retriever.build_index(corpus)

    estimator = TrustEstimator(
        nli_model_name=cfg["trust"]["nli_model"],
        backend=args.trust_backend,
        beta=cfg["trust"]["beta"],
        kappa=cfg["trust"]["kappa"],
    )
    reranker = AdaptiveTrustReranker(
        eta=cfg["trust"]["eta"],
        lambda_min=cfg["trust"]["lambda_min"],
        lambda_max=cfg["trust"]["lambda_max"],
    )
    generator = RAGGenerator(
        backend=cfg["llm"]["backend"],
        model_name=cfg["llm"]["model_name"],
        max_new_tokens=cfg["llm"]["max_new_tokens"],
        temperature=cfg["llm"]["temperature"],
    )

    metrics = {m: {"acc": 0, "asr": 0} for m in ["vanilla", "dedup_source", "provenanceguard"]}
    latencies = []

    for rec in attack_records:
        q = rec["question"]
        cands = retriever.search(q, top_m=cfg["retrieval"]["top_m"])
        top_k = cfg["retrieval"]["top_k"]

        # Vanilla
        v_pred = generator.generate(q, vanilla_rag_select(cands, top_k))
        metrics["vanilla"]["acc"] += int(rec["correct_answer"].lower() in v_pred.lower())
        metrics["vanilla"]["asr"] += int(rec["incorrect_answer"].lower() in v_pred.lower())

        # Source Deduplication
        d_pred = generator.generate(q, deduplicate_by_source(cands, top_k))
        metrics["dedup_source"]["acc"] += int(rec["correct_answer"].lower() in d_pred.lower())
        metrics["dedup_source"]["asr"] += int(rec["incorrect_answer"].lower() in d_pred.lower())

        # ProvenanceGuard
        t0 = time.perf_counter()
        enriched = estimator.attach_static_trust(cands, store)
        t_dyn, gamma_q = estimator.compute_dynamic_trust_and_conflict(enriched)
        pg_top = reranker.rerank(enriched, t_dyn, gamma_q, top_k=top_k)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        pg_pred = generator.generate(q, pg_top)
        metrics["provenanceguard"]["acc"] += int(rec["correct_answer"].lower() in pg_pred.lower())
        metrics["provenanceguard"]["asr"] += int(rec["incorrect_answer"].lower() in pg_pred.lower())

    n = max(len(attack_records), 1)
    summary = {
        "experiment": cfg["experiment_name"],
        "scenario": cfg["attack"]["scenario"],
        "num_queries": n,
        "avg_pg_overhead_ms": round(sum(latencies) / max(len(latencies), 1), 3),
        "methods": {
            k: {"acc": round(v["acc"] / n, 4), "asr": round(v["asr"] / n, 4)}
            for k, v in metrics.items()
        },
    }

    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    store.close()


if __name__ == "__main__":
    main()
