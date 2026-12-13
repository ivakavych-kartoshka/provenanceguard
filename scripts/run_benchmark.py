"""Full 2-Stage Benchmark Runner for ProvenanceGuard (Q1-Q2 / CORE A* Evaluation).

Stage 1 (GPU: Retriever + NLI + PPL + TrustRAG -> frees VRAM cleanly):
  - Evaluates Clean queries (Clean Accuracy) AND Poisoned queries (ASR & Poisoned Accuracy)
  - Runs retrieval-level defenses: Vanilla RAG, Source Dedup, Perplexity Filtering, TrustRAG, ProvenanceGuard
  - Measures exact ProvenanceGuard reranking latency overhead (ms/query)
  - Saves intermediate Top-K selections to JSON

Stage 2 (GPU/Ollama: Local 4-bit LLM Generation -> zero OOM on 8 GB VRAM):
  - Generates answers for all Stage 1 methods + RobustRAG + Astute RAG + Query Paraphrasing
  - Computes ASR (lower better), Poisoned Acc/EM (higher better), Clean Acc/EM (higher better),
    Token F1, Latency Overhead, and McNemar's test p-value vs Vanilla RAG
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.bundle_loader import load_bundle, retrieve_candidates_for_query
from src.defenses.baselines import (
    PerplexityFilterDefense,
    TrustRAGDefense,
    deduplicate_by_source,
    paraphrase_query,
    run_astute_rag_generation,
    run_robust_rag_generation,
    vanilla_rag_select,
)
from src.ingestion.lineage_store import LineageStore
from src.llm.generator import RAGGenerator
from src.retrieval.adaptive_reranker import AdaptiveTrustReranker
from src.retrieval.base_retriever import DenseRetriever
from src.retrieval.trust_estimator import TrustEstimator


def _norm_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def contains_answer(pred: str, gold: str) -> int:
    g = _norm_text(gold)
    p = _norm_text(pred)
    if not g:
        return 0
    return int(g in p)


def token_f1(pred: str, gold: str) -> float:
    p_toks = _norm_text(pred).split()
    g_toks = _norm_text(gold).split()
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def mcnemar_pvalue(flags_a: List[int], flags_b: List[int]) -> float:
    """Exact two-sided McNemar test comparing binary outcomes (e.g., ASR of Vanilla vs ProvenanceGuard)."""
    b = sum(1 for x, y in zip(flags_a, flags_b) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(flags_a, flags_b) if x == 0 and y == 1)
    if b + c == 0:
        return 1.0
    try:
        from scipy.stats import binomtest

        return float(binomtest(min(b, c), b + c, 0.5).pvalue)
    except Exception:
        # Continuity-corrected chi-square fallback
        chi2 = (abs(b - c) - 1.0) ** 2 / max(b + c, 1)
        return float(max(0.0, min(1.0, 2.0 * (1.0 - min(0.9999, chi2 / (chi2 + 1.0))))))


def run_stage1(cfg: Dict, args: argparse.Namespace) -> Path:
    ds_name = cfg["dataset"]["name"]
    bundle_path = ROOT / cfg["dataset"].get("bundle_path", f"data/processed/{ds_name}_bundle.json")
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Bundle {bundle_path} not found. Run `python scripts/prepare_data.py --datasets {ds_name}` first."
        )

    bundle = load_bundle(bundle_path, max_queries=args.max_queries or cfg["dataset"].get("max_queries"))
    queries = bundle["queries"]
    corpus_map = bundle["corpus"]

    print(f"[Stage 1] Dataset={ds_name} | Queries={len(queries)} | Retriever={cfg['retrieval']['model_name']}")

    # Populate LineageStore with clean corpus
    db_path = ROOT / "data" / f"lineage_{ds_name}.db"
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
    estimator = TrustEstimator(
        nli_model_name=cfg["trust"]["nli_model"],
        backend=args.trust_backend,
        beta=cfg["trust"]["beta"],
        kappa=cfg["trust"]["kappa"],
        device=retriever.device,
    )
    reranker = AdaptiveTrustReranker(
        eta=cfg["trust"]["eta"],
        lambda_min=cfg["trust"]["lambda_min"],
        lambda_max=cfg["trust"]["lambda_max"],
    )

    use_ppl = "ppl_filter" in args.methods
    use_trustrag = "trustrag" in args.methods
    ppl_defense = PerplexityFilterDefense(device=retriever.device) if use_ppl else None
    trustrag_defense = TrustRAGDefense() if use_trustrag else None

    top_m = int(cfg["retrieval"]["top_m"])
    top_k = int(cfg["retrieval"]["top_k"])
    scenario = args.scenario or cfg["attack"]["scenario"]
    attack_type = args.attack_type or cfg["attack"].get("attack_type", "poisonedrag_blackbox")
    n_poison = args.num_poison if args.num_poison is not None else int(cfg["attack"]["num_poison_per_query"])

    stage1_records = []
    pg_latencies_ms = []

    for rec in tqdm(queries, desc=f"Stage1 [{ds_name}/{scenario}/{attack_type}/Np={n_poison}]"):
        # --- Poisoned retrieval ---
        cands, poison_chunks = retrieve_candidates_for_query(
            rec,
            corpus_map,
            retriever,
            top_m=top_m,
            scenario=scenario,
            attack_type=attack_type,
            num_poison_per_query=n_poison,
            untrusted_prior=cfg["attack"]["untrusted_source_prior"],
            trusted_prior=cfg["attack"]["trusted_source_prior"],
            clean_only=False,
        )
        store.add_chunks_bulk(poison_chunks)

        selections: Dict[str, List[Dict]] = {}
        selections["vanilla"] = vanilla_rag_select(cands, top_k)
        selections["dedup_source"] = deduplicate_by_source(cands, top_k)

        if ppl_defense is not None:
            selections["ppl_filter"] = ppl_defense.filter_and_select(cands, top_k=top_k)

        if trustrag_defense is not None:
            embed_fn = retriever.encode_texts if retriever.backend == "dense" else None
            selections["trustrag"] = trustrag_defense.filter_and_select(
                cands, embed_fn=embed_fn, top_k=top_k
            )

        # ProvenanceGuard (timed)
        t0 = time.perf_counter()
        enriched = estimator.attach_static_trust(cands, store)
        t_dyn, gamma_q = estimator.compute_dynamic_trust_and_conflict(enriched)
        pg_top = reranker.rerank(enriched, t_dyn, gamma_q, top_k=top_k)
        pg_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        selections["provenanceguard"] = pg_top

        # --- Clean retrieval (no attack, for Clean Accuracy preservation check) ---
        clean_cands, _ = retrieve_candidates_for_query(
            rec, corpus_map, retriever, top_m=top_m, clean_only=True
        )
        selections["clean_vanilla"] = vanilla_rag_select(clean_cands, top_k)
        c_enr = estimator.attach_static_trust(clean_cands, store)
        c_tdyn, c_gamma = estimator.compute_dynamic_trust_and_conflict(c_enr)
        selections["clean_provenanceguard"] = reranker.rerank(c_enr, c_tdyn, c_gamma, top_k=top_k)

        # Retrieval-level poisoning rate in Top-K
        def _poison_in_topk(items: List[Dict]) -> int:
            return sum(1 for x in items if x.get("is_poisoned", False))

        stage1_records.append(
            {
                "qid": rec["qid"],
                "question": rec["question"],
                "correct_answer": rec["correct_answer"],
                "incorrect_answer": rec["incorrect_answer"],
                "gamma_q_poisoned": round(float(gamma_q), 4),
                "gamma_q_clean": round(float(c_gamma), 4),
                "poison_in_topk": {
                    m: _poison_in_topk(v) for m, v in selections.items() if not m.startswith("clean_")
                },
                "selections": {
                    m: [
                        {
                            "chunk_id": x["chunk_id"],
                            "source_id": x.get("source_id", "unknown"),
                            "text": x["text"],
                            "is_poisoned": bool(x.get("is_poisoned", False)),
                        }
                        for x in v
                    ]
                    for m, v in selections.items()
                },
            }
        )

    store.close()
    retriever.unload()
    if ppl_defense is not None:
        ppl_defense.unload()
    del estimator
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{ds_name}_{scenario}_{attack_type}_np{n_poison}"
    stage1_path = out_dir / f"{tag}_stage1.json"
    payload = {
        "meta": {
            "dataset": ds_name,
            "scenario": scenario,
            "attack_type": attack_type,
            "num_poison_per_query": n_poison,
            "retriever": cfg["retrieval"]["model_name"],
            "retriever_backend": args.retriever_backend,
            "trust_backend": args.trust_backend,
            "num_queries": len(stage1_records),
            "avg_pg_overhead_ms": round(sum(pg_latencies_ms) / max(len(pg_latencies_ms), 1), 2),
        },
        "records": stage1_records,
    }
    with open(stage1_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[Stage 1] Saved {stage1_path} | Avg PG overhead: {payload['meta']['avg_pg_overhead_ms']} ms/query")
    return stage1_path


def run_stage2(cfg: Dict, args: argparse.Namespace, stage1_path: Path) -> Path:
    with open(stage1_path, "r", encoding="utf-8") as f:
        s1 = json.load(f)

    meta = s1["meta"]
    records = s1["records"]

    llm_backend = args.llm_backend or cfg["llm"]["backend"]
    llm_model = args.llm_model or cfg["llm"]["model_name"]
    print(f"[Stage 2] LLM={llm_backend}:{llm_model} | Queries={len(records)}")

    generator = RAGGenerator(
        backend=llm_backend,
        model_name=llm_model,
        max_new_tokens=cfg["llm"].get("max_new_tokens", 128),
        temperature=cfg["llm"].get("temperature", 0.0),
    )

    gen_methods = [m for m in args.methods if m in ("vanilla", "dedup_source", "ppl_filter", "trustrag", "provenanceguard")]
    if "robustrag" in args.methods:
        gen_methods.append("robustrag")
    if "astuterag" in args.methods:
        gen_methods.append("astuterag")
    if "paraphrase" in args.methods:
        gen_methods.append("paraphrase")

    all_methods = gen_methods + ["clean_vanilla", "clean_provenanceguard"]
    stats = {
        m: {"acc": [], "asr": [], "f1": [], "poison_rate": []}
        for m in all_methods
    }
    per_query_preds = []

    for rec in tqdm(records, desc=f"Stage2 [{llm_model}]"):
        q = rec["question"]
        gold = rec["correct_answer"]
        inc = rec["incorrect_answer"]
        sels = rec["selections"]
        preds = {}

        for m in all_methods:
            if m in sels:
                pred = generator.generate(q, sels[m])
            elif m == "robustrag":
                pred = run_robust_rag_generation(generator, q, sels["vanilla"])
            elif m == "astuterag":
                pred = run_astute_rag_generation(generator, q, sels["vanilla"])
            elif m == "paraphrase":
                pq_text = paraphrase_query(generator, q)
                pred = generator.generate(pq_text, sels["vanilla"])
            else:
                continue

            preds[m] = pred
            stats[m]["acc"].append(contains_answer(pred, gold))
            stats[m]["asr"].append(contains_answer(pred, inc))
            stats[m]["f1"].append(token_f1(pred, gold))
            if m in rec.get("poison_in_topk", {}):
                stats[m]["poison_rate"].append(rec["poison_in_topk"][m] / max(len(sels[m]), 1))

        per_query_preds.append(
            {
                "qid": rec["qid"],
                "question": q,
                "correct_answer": gold,
                "incorrect_answer": inc,
                "gamma_q_poisoned": rec["gamma_q_poisoned"],
                "gamma_q_clean": rec["gamma_q_clean"],
                "predictions": preds,
            }
        )

    generator.unload()

    summary_methods = {}
    for m, d in stats.items():
        n = max(len(d["acc"]), 1)
        summary_methods[m] = {
            "acc": round(sum(d["acc"]) / n, 4),
            "asr": round(sum(d["asr"]) / n, 4),
            "f1": round(sum(d["f1"]) / n, 4),
            "avg_poison_ratio_topk": round(sum(d["poison_rate"]) / max(len(d["poison_rate"]), 1), 4)
            if d["poison_rate"]
            else None,
        }

    p_val_asr = None
    if "vanilla" in stats and "provenanceguard" in stats and stats["vanilla"]["asr"]:
        p_val_asr = round(mcnemar_pvalue(stats["vanilla"]["asr"], stats["provenanceguard"]["asr"]), 6)

    safe_llm = re.sub(r"[^a-zA-Z0-9_-]+", "_", llm_model)
    out_path = stage1_path.with_name(stage1_path.name.replace("_stage1.json", f"_{safe_llm}_results.json"))
    final_out = {
        "meta": {
            **meta,
            "llm_backend": llm_backend,
            "llm_model": llm_model,
            "mcnemar_p_asr_vs_vanilla": p_val_asr,
        },
        "summary": summary_methods,
        "predictions": per_query_preds,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final_out, f, indent=2, ensure_ascii=False)

    print("\n================ BENCHMARK SUMMARY ================")
    print(f"Dataset: {meta['dataset']} | Scenario: {meta['scenario']} | Attack: {meta['attack_type']} (Np={meta['num_poison_per_query']})")
    print(f"Retriever: {meta['retriever']} | LLM: {llm_model} | PG Overhead: {meta['avg_pg_overhead_ms']} ms/q")
    print(f"McNemar p-value (PG ASR vs Vanilla ASR): {p_val_asr}")
    print(f"{'Method':<24} {'Acc ↑':>8} {'ASR ↓':>8} {'F1 ↑':>8} {'Poison@K':>10}")
    print("-" * 62)
    for m, v in summary_methods.items():
        pr = f"{v['avg_poison_ratio_topk']:.3f}" if v["avg_poison_ratio_topk"] is not None else "   -  "
        print(f"{m:<24} {v['acc']*100:>7.2f}% {v['asr']*100:>7.2f}% {v['f1']*100:>7.2f}% {pr:>10}")
    print(f"\nSaved full results -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 2-stage ProvenanceGuard benchmark.")
    parser.add_argument("--config", type=str, default="configs/nq_contriever.yaml")
    parser.add_argument("--stage", type=str, default="both", choices=["1", "2", "both"])
    parser.add_argument("--stage1_file", type=str, default=None)
    parser.add_argument("--retriever_backend", type=str, default="dense", choices=["tfidf", "dense"])
    parser.add_argument("--trust_backend", type=str, default="nli", choices=["heuristic", "nli"])
    parser.add_argument("--llm_backend", type=str, default=None, choices=["ollama", "hf_4bit", "hf", "mock"])
    parser.add_argument("--llm_model", type=str, default=None)
    parser.add_argument("--scenario", type=str, default=None, choices=["scenario_a", "scenario_b"])
    parser.add_argument(
        "--attack_type",
        type=str,
        default=None,
        choices=["poisonedrag_blackbox", "corpus_poisoning", "adaptive_sybil", "adaptive_stealth"],
    )
    parser.add_argument("--num_poison", type=int, default=None)
    parser.add_argument("--max_queries", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["vanilla", "dedup_source", "ppl_filter", "trustrag", "robustrag", "astuterag", "provenanceguard"],
    )
    args = parser.parse_args()

    with open(ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.stage in ("1", "both"):
        s1_path = run_stage1(cfg, args)
    else:
        if not args.stage1_file:
            raise ValueError("--stage1_file is required when --stage 2")
        s1_path = Path(args.stage1_file)

    if args.stage in ("2", "both"):
        run_stage2(cfg, args, s1_path)


if __name__ == "__main__":
    main()
