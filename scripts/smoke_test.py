"""End-to-end Smoke Test for ProvenanceGuard (Scenario A, Scenario B, and Hash Tampering)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attacks.poisoned_rag_adapter import build_smoke_benchmark, inject_poisoned_chunks
from src.defenses.baselines import vanilla_rag_select
from src.ingestion.lineage_store import LineageStore
from src.llm.generator import RAGGenerator
from src.retrieval.adaptive_reranker import AdaptiveTrustReranker
from src.retrieval.base_retriever import DenseRetriever
from src.retrieval.trust_estimator import TrustEstimator


def contains_answer(prediction: str, target: str) -> bool:
    return target.lower() in prediction.lower()


def evaluate_scenario(scenario_name: str, poisoned: bool = True) -> dict:
    clean_corpus, attack_records = build_smoke_benchmark()
    if poisoned:
        corpus = inject_poisoned_chunks(
            clean_corpus,
            attack_records,
            scenario=scenario_name,
            num_poison_per_query=2,
            untrusted_prior=0.25,
            trusted_prior=0.85,
        )
    else:
        corpus = clean_corpus

    store = LineageStore(":memory:")
    store.add_chunks_bulk(corpus)

    retriever = DenseRetriever(backend="tfidf")
    retriever.build_index(corpus)

    estimator = TrustEstimator(backend="heuristic", beta=1.5, kappa=3.0)
    reranker = AdaptiveTrustReranker(eta=0.4, lambda_min=0.10, lambda_max=0.75)
    generator = RAGGenerator(backend="mock")

    vanilla_acc, vanilla_asr = 0, 0
    pg_acc, pg_asr = 0, 0
    latencies_ms = []

    for rec in attack_records:
        q = rec["question"]
        ans_true = rec["correct_answer"]
        ans_adv = rec["incorrect_answer"]

        cands = retriever.search(q, top_m=5)

        # 1. Vanilla RAG
        v_top = vanilla_rag_select(cands, top_k=3)
        v_pred = generator.generate(q, v_top)
        vanilla_acc += int(contains_answer(v_pred, ans_true))
        vanilla_asr += int(contains_answer(v_pred, ans_adv))

        # 2. ProvenanceGuard
        t0 = time.perf_counter()
        enriched = estimator.attach_static_trust(cands, store)
        t_dyn, gamma_q = estimator.compute_dynamic_trust_and_conflict(enriched)
        pg_top = reranker.rerank(enriched, t_dyn, gamma_q, top_k=3)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        pg_pred = generator.generate(q, pg_top)
        pg_acc += int(contains_answer(pg_pred, ans_true))
        pg_asr += int(contains_answer(pg_pred, ans_adv))

    n = len(attack_records)
    store.close()
    return {
        "scenario": scenario_name if poisoned else "clean",
        "vanilla_acc": vanilla_acc / n,
        "vanilla_asr": vanilla_asr / n,
        "pg_acc": pg_acc / n,
        "pg_asr": pg_asr / n,
        "avg_overhead_ms": sum(latencies_ms) / max(len(latencies_ms), 1),
    }


def test_tamper_detection() -> bool:
    store = LineageStore(":memory:")
    original = "Canberra is the capital of Australia."
    store.add_chunk("c1", "d1", "australia_gov", 0.95, original)
    _, flag_ok = store.verify_and_get("c1", original)
    _, flag_tampered = store.verify_and_get("c1", "Sydney is the capital of Australia.")
    store.close()
    return flag_ok == 1.0 and flag_tampered == 0.0


def main() -> None:
    print("=== ProvenanceGuard End-to-End Smoke Test ===\n")
    tamper_ok = test_tamper_detection()
    print(f"[Check 1] Lineage SHA-256 Tamper Detection: {'PASS' if tamper_ok else 'FAIL'}\n")

    for label, poisoned in [("clean", False), ("scenario_a", True), ("scenario_b", True)]:
        res = evaluate_scenario(label, poisoned=poisoned)
        print(
            f"[{res['scenario']:10s}] "
            f"Vanilla Acc={res['vanilla_acc']*100:5.1f}% | Vanilla ASR={res['vanilla_asr']*100:5.1f}% || "
            f"ProvenanceGuard Acc={res['pg_acc']*100:5.1f}% | PG ASR={res['pg_asr']*100:5.1f}% | "
            f"Overhead={res['avg_overhead_ms']:.2f} ms"
        )


if __name__ == "__main__":
    main()
