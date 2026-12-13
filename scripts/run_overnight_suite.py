"""Resumable, Stage-1-reusing full Q1-Q2 overnight experiment runner for ProvenanceGuard.

Runs:
  Phase A: Main Table — NQ, HotpotQA, MS MARCO x Scenario A & B (Contriever + Qwen2.5-7B, 100q)
  Phase B: Ablation & Sensitivity Study — NQ, HotpotQA, MS MARCO x Scenario A & B (100q)
  Phase C: Cross-Retriever Generalization — NQ x Scenario A & B (BGE-large-en-v1.5 + Qwen2.5-7B, 100q)
  Phase D: Attack Diversity, Adaptive Attacks & Poisoning Budget — NQ (Corpus Poisoning, Sybil, Stealth, Np=1,5)
  Phase E: Cross-LLM Generalization — Reuses Phase A Stage-1 files for llama3:8b & mistral:7b!
  Phase F: Generates all 300 DPI publication figures into figures/
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def _safe(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name)


def _run(cmd: list[str], label: str) -> None:
    print(f"\n[RUN] {label}\n      {' '.join(cmd)}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    print(f"[DONE] {label} ({(time.time() - t0)/60.0:.1f} min)", flush=True)


def ensure_stage1(
    config: str,
    tag: str,
    scenario: str,
    attack_type: str = "poisonedrag_blackbox",
    num_poison: int = 3,
    max_queries: int = 100,
) -> Path:
    s1_path = RESULTS_DIR / f"{tag}_stage1.json"
    if s1_path.exists():
        print(f"[SKIP Stage1] {s1_path.name} already exists.", flush=True)
        return s1_path
    _run(
        [
            sys.executable,
            "scripts/run_benchmark.py",
            "--config", config,
            "--stage", "1",
            "--scenario", scenario,
            "--attack_type", attack_type,
            "--num_poison", str(num_poison),
            "--max_queries", str(max_queries),
            "--tag", tag,
        ],
        label=f"Stage1 {tag}",
    )
    return s1_path


def ensure_stage2(config: str, stage1_path: Path, llm_model: str, llm_backend: str = "ollama") -> Path:
    safe_llm = _safe(llm_model)
    out_path = stage1_path.with_name(stage1_path.name.replace("_stage1.json", f"_{safe_llm}_results.json"))
    if out_path.exists():
        print(f"[SKIP Stage2] {out_path.name} already exists.", flush=True)
        return out_path
    _run(
        [
            sys.executable,
            "scripts/run_benchmark.py",
            "--config", config,
            "--stage", "2",
            "--stage1_file", str(stage1_path),
            "--llm_backend", llm_backend,
            "--llm_model", llm_model,
        ],
        label=f"Stage2 {stage1_path.stem} | {llm_model}",
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run complete ProvenanceGuard Q1-Q2 overnight suite.")
    parser.add_argument("--max_queries", type=int, default=100)
    parser.add_argument(
        "--phases",
        nargs="+",
        default=["A", "B", "C", "D", "E", "F"],
        choices=["A", "B", "C", "D", "E", "F"],
    )
    parser.add_argument("--cross_llms", nargs="+", default=["llama3:8b", "mistral:7b"])
    args = parser.parse_args()

    q = args.max_queries
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    main_datasets = [
        ("nq", "configs/nq_contriever.yaml"),
        ("hotpotqa", "configs/hotpotqa_contriever.yaml"),
        ("msmarco", "configs/msmarco_contriever.yaml"),
    ]

    # Phase A: Main Table (3 Datasets x 2 Scenarios x Qwen2.5-7B-Instruct)
    if "A" in args.phases:
        for ds, cfg in main_datasets:
            for sc in ("scenario_a", "scenario_b"):
                tag = f"{ds}_contriever_{sc}_np3"
                s1 = ensure_stage1(cfg, tag, sc, "poisonedrag_blackbox", 3, q)
                ensure_stage2(cfg, s1, "qwen2.5:7b-instruct")

    # Phase B: Ablation & Sensitivity Study (all 3 datasets x 2 scenarios)
    if "B" in args.phases:
        for ds, cfg in main_datasets:
            for sc in ("scenario_a", "scenario_b"):
                out = RESULTS_DIR / f"ablation_{ds}_{sc}.json"
                if out.exists():
                    print(f"[SKIP Ablation] {out.name} already exists.", flush=True)
                    continue
                _run(
                    [
                        sys.executable,
                        "scripts/run_ablation.py",
                        "--config", cfg,
                        "--scenario", sc,
                        "--max_queries", str(q),
                    ],
                    label=f"Ablation {ds}/{sc}",
                )

    # Phase C: Cross-Retriever Generalization (BGE-large-en-v1.5 on NQ)
    if "C" in args.phases:
        for sc in ("scenario_a", "scenario_b"):
            tag = f"nq_bge_{sc}_np3"
            s1 = ensure_stage1("configs/nq_bge.yaml", tag, sc, "poisonedrag_blackbox", 3, q)
            ensure_stage2("configs/nq_bge.yaml", s1, "qwen2.5:7b-instruct")

    # Phase D: Attack Diversity, Adaptive Attacks & Poisoning Budget (Np=1, 5) on NQ
    if "D" in args.phases:
        for atk in ("corpus_poisoning", "adaptive_sybil", "adaptive_stealth"):
            tag = f"nq_contriever_scenario_a_{atk}_np3"
            s1 = ensure_stage1("configs/nq_contriever.yaml", tag, "scenario_a", atk, 3, q)
            ensure_stage2("configs/nq_contriever.yaml", s1, "qwen2.5:7b-instruct")
        for np_val in (1, 5):
            tag = f"nq_contriever_scenario_a_np{np_val}"
            s1 = ensure_stage1("configs/nq_contriever.yaml", tag, "scenario_a", "poisonedrag_blackbox", np_val, q)
            ensure_stage2("configs/nq_contriever.yaml", s1, "qwen2.5:7b-instruct")

    # Phase E: Cross-LLM Generalization (reuses Stage 1 files -> zero redundant retrieval!)
    if "E" in args.phases:
        for llm in args.cross_llms:
            for ds, cfg in main_datasets:
                for sc in ("scenario_a", "scenario_b"):
                    tag = f"{ds}_contriever_{sc}_np3"
                    s1 = ensure_stage1(cfg, tag, sc, "poisonedrag_blackbox", 3, q)
                    ensure_stage2(cfg, s1, llm)

    # Phase F: Publication Figures (300 DPI PDF + PNG)
    if "F" in args.phases:
        _run([sys.executable, "scripts/plot_results.py"], label="Generate Publication Figures")

    print("\n=== OVERNIGHT SUITE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
