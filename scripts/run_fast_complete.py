"""Fast, resumable completion runner for all Q1-Q2 ProvenanceGuard tables & figures."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _run(cmd: list[str], label: str) -> None:
    print(f"\n[RUN] {label}\n      {' '.join(cmd)}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    print(f"[DONE] {label} ({(time.time() - t0)/60.0:.1f} min)", flush=True)


def run_benchmark_if_missing(
    config: str,
    tag: str,
    scenario: str,
    llm_model: str,
    methods: list[str],
    attack_type: str = "poisonedrag_blackbox",
    num_poison: int = 3,
    max_queries: int = 100,
    reuse_stage1_tag: str | None = None,
) -> None:
    import re

    safe_llm = re.sub(r"[^a-zA-Z0-9_-]+", "_", llm_model)
    s1_tag = reuse_stage1_tag or tag
    s1_path = RESULTS / f"{s1_tag}_stage1.json"
    out_path = RESULTS / f"{s1_tag}_{safe_llm}_results.json"

    if out_path.exists():
        print(f"[SKIP] {out_path.name} already exists.", flush=True)
        return

    if not s1_path.exists():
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
                "--tag", s1_tag,
                "--methods", *methods,
            ],
            label=f"Stage1 {s1_tag}",
        )

    _run(
        [
            sys.executable,
            "scripts/run_benchmark.py",
            "--config", config,
            "--stage", "2",
            "--stage1_file", str(s1_path),
            "--llm_backend", "ollama",
            "--llm_model", llm_model,
            "--methods", *methods,
        ],
        label=f"Stage2 {s1_tag} | {llm_model}",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, required=True, choices=["main", "cross_llm", "bge_adaptive", "ablation"])
    parser.add_argument("--max_queries", type=int, default=100)
    args = parser.parse_args()
    q = args.max_queries

    if args.part == "main":
        # 1. PG-Full (with Conflict-Gated Trust Filter) on NQ (A & B) and HotpotQA (A)
        for ds, cfg, sc in [
            ("nq", "configs/nq_contriever.yaml", "scenario_a"),
            ("nq", "configs/nq_contriever.yaml", "scenario_b"),
            ("hotpotqa", "configs/hotpotqa_contriever.yaml", "scenario_a"),
        ]:
            run_benchmark_if_missing(
                cfg,
                f"{ds}_contriever_{sc}_np3_pgfull",
                sc,
                "qwen2.5:7b-instruct",
                ["vanilla", "provenanceguard"],
                max_queries=q,
            )

        # 2. Full baselines + PG-Full on HotpotQA (B) and MS MARCO (A & B)
        for ds, cfg, sc in [
            ("hotpotqa", "configs/hotpotqa_contriever.yaml", "scenario_b"),
            ("msmarco", "configs/msmarco_contriever.yaml", "scenario_a"),
            ("msmarco", "configs/msmarco_contriever.yaml", "scenario_b"),
        ]:
            run_benchmark_if_missing(
                cfg,
                f"{ds}_contriever_{sc}_np3_full",
                sc,
                "qwen2.5:7b-instruct",
                ["vanilla", "dedup_source", "ppl_filter", "trustrag", "provenanceguard"],
                max_queries=q,
            )

    elif args.part == "ablation":
        for ds, cfg in [
            ("nq", "configs/nq_contriever.yaml"),
            ("hotpotqa", "configs/hotpotqa_contriever.yaml"),
            ("msmarco", "configs/msmarco_contriever.yaml"),
        ]:
            for sc in ("scenario_a", "scenario_b"):
                out = RESULTS / f"ablation_{ds}_{sc}.json"
                if out.exists():
                    print(f"[SKIP] {out.name}", flush=True)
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

    elif args.part == "cross_llm":
        # Reuse PG-Full Stage 1 on NQ Scenario A & B for llama3:8b & mistral:7b
        for sc in ("scenario_a", "scenario_b"):
            s1_tag = f"nq_contriever_{sc}_np3_cross"
            for llm in ("llama3:8b", "mistral:7b"):
                run_benchmark_if_missing(
                    "configs/nq_contriever.yaml",
                    s1_tag,
                    sc,
                    llm,
                    ["vanilla", "dedup_source", "trustrag", "provenanceguard"],
                    max_queries=q,
                    reuse_stage1_tag=s1_tag,
                )

    elif args.part == "bge_adaptive":
        # Cross-Retriever: BGE-large-en-v1.5 on NQ Scenario A & B
        for sc in ("scenario_a", "scenario_b"):
            run_benchmark_if_missing(
                "configs/nq_bge.yaml",
                f"nq_bge_{sc}_np3",
                sc,
                "qwen2.5:7b-instruct",
                ["vanilla", "trustrag", "provenanceguard"],
                max_queries=q,
            )
        # Adaptive Attacks + Corpus Poisoning + Poisoning Budget Np=1, 5 on NQ
        for atk, np_val in [
            ("corpus_poisoning", 3),
            ("adaptive_sybil", 3),
            ("adaptive_stealth", 3),
            ("poisonedrag_blackbox", 1),
            ("poisonedrag_blackbox", 5),
        ]:
            run_benchmark_if_missing(
                "configs/nq_contriever.yaml",
                f"nq_contriever_scenario_a_{atk}_np{np_val}",
                "scenario_a",
                "qwen2.5:7b-instruct",
                ["vanilla", "trustrag", "provenanceguard"],
                attack_type=atk,
                num_poison=np_val,
                max_queries=q,
            )


if __name__ == "__main__":
    main()
