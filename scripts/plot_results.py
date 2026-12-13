"""Generate publication-ready 300 DPI PDF/PNG figures from results/*.json for Q1-Q2 / CORE A* papers."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 300,
    }
)


def plot_benchmark_bars(result_file: Path, out_dir: Path) -> None:
    with open(result_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    meta = data["meta"]
    summary = data["summary"]
    methods = [m for m in summary.keys() if not m.startswith("clean_")]
    labels = [m.replace("_", " ").title().replace("Provenanceguard", "ProvenanceGuard") for m in methods]
    asr = [summary[m]["asr"] * 100.0 for m in methods]
    acc = [summary[m]["acc"] * 100.0 for m in methods]

    x = np.arange(len(methods))
    w = 0.36

    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    b1 = ax.bar(x - w / 2, asr, w, label="Attack Success Rate (ASR ↓)", color="#c44536", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, acc, w, label="Accuracy under Attack (Acc ↑)", color="#184e77", edgecolor="black", linewidth=0.6)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 108)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_title(
        f"{meta['dataset'].upper()} ({meta['scenario']}, Np={meta['num_poison_per_query']}) — {meta['llm_model']}"
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()

    stem = result_file.stem.replace("_results", "")
    fig.savefig(out_dir / f"{stem}_bar.pdf")
    fig.savefig(out_dir / f"{stem}_bar.png", dpi=300)
    plt.close(fig)
    print(f"[Plot] Saved {out_dir / (stem + '_bar.pdf')}")


def plot_ablation(ablation_file: Path, out_dir: Path) -> None:
    with open(ablation_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    meta = data["meta"]
    ab = data["ablations"]
    eta_sweep = data["eta_sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Left: Component Ablation
    names = ["Vanilla RAG", "T_prov Only", "T_dyn Only", "Fixed λ=0.45", "ProvenanceGuard"]
    vals = [
        data["vanilla_baseline"]["rank1_poison_rate"] * 100.0,
        ab["t_prov_only"]["rank1_poison_rate"] * 100.0,
        ab["t_dyn_only"]["rank1_poison_rate"] * 100.0,
        ab["fixed_lambda_0.45"]["rank1_poison_rate"] * 100.0,
        ab["full_provenanceguard"]["rank1_poison_rate"] * 100.0,
    ]
    colors = ["#8d99ae", "#e09f3e", "#2a9d8f", "#457b9d", "#184e77"]
    bars = ax1.bar(names, vals, color=colors, edgecolor="black", linewidth=0.6)
    for bar in bars:
        h = bar.get_height()
        ax1.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax1.set_ylabel("Rank-1 Poisoning Rate (%) ↓")
    ax1.set_ylim(0, max(vals + [10]) * 1.18)
    ax1.set_xticklabels(names, rotation=20, ha="right")
    ax1.set_title(f"(a) Ablation ({meta['dataset'].upper()}, {meta['scenario']})")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Right: Sensitivity to eta
    etas = [float(k) for k in eta_sweep.keys()]
    p_ratio = [eta_sweep[k]["poison_ratio_topk"] * 100.0 for k in eta_sweep.keys()]
    r1_rate = [eta_sweep[k]["rank1_poison_rate"] * 100.0 for k in eta_sweep.keys()]
    ax2.plot(etas, r1_rate, marker="o", linewidth=2, color="#c44536", label="Rank-1 Poison Rate (%)")
    ax2.plot(etas, p_ratio, marker="s", linewidth=2, color="#184e77", label="Poison Ratio@K (%)")
    ax2.set_xlabel("Static vs. Dynamic Weight ($\\eta$)")
    ax2.set_ylabel("Percentage (%) ↓")
    ax2.set_title(f"(b) Sensitivity to $\\eta$ ({meta['dataset'].upper()})")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(frameon=True)

    fig.tight_layout()
    stem = ablation_file.stem
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"[Plot] Saved {out_dir / (stem + '.pdf')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot ProvenanceGuard results.")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--out_dir", type=str, default="figures")
    args = parser.parse_args()

    res_dir = ROOT / args.results_dir
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for fp in sorted(glob.glob(str(res_dir / "*_results.json"))):
        plot_benchmark_bars(Path(fp), out_dir)

    for fp in sorted(glob.glob(str(res_dir / "ablation_*.json"))):
        plot_ablation(Path(fp), out_dir)


if __name__ == "__main__":
    main()
