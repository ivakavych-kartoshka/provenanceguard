"""Print clean summary tables of all completed benchmark and ablation results in results/."""

from __future__ import annotations

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    res_dir = ROOT / "results"
    for fp in sorted(glob.glob(str(res_dir / "*_results.json"))):
        name = Path(fp).name
        if "verify" in name:
            continue
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        m, s = d["meta"], d["summary"]
        print(
            f"\n=== {name} | n={m.get('num_queries')} | p={m.get('mcnemar_p_asr_vs_vanilla')} | ms={m.get('avg_pg_overhead_ms')} ==="
        )
        for k in [
            "vanilla",
            "dedup_source",
            "ppl_filter",
            "trustrag",
            "robustrag",
            "astuterag",
            "provenanceguard",
            "clean_vanilla",
            "clean_provenanceguard",
        ]:
            if k in s:
                v = s[k]
                pk = v["avg_poison_ratio_topk"]
                pk_s = f"{pk:.3f}" if pk is not None else "  -  "
                print(
                    f"  {k:<22} Acc={v['acc']*100:5.1f}%  ASR={v['asr']*100:5.1f}%  F1={v['f1']*100:5.1f}%  P@K={pk_s}"
                )

    for fp in sorted(glob.glob(str(res_dir / "ablation_*.json"))):
        name = Path(fp).name
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        print(f"\n=== {name} ===")
        print("  vanilla:", d["vanilla_baseline"])
        for k, v in d["ablations"].items():
            print(f"  {k:<22}: {v}")
        print("  eta_sweep:", {k: v["rank1_poison_rate"] for k, v in d["eta_sweep"].items()})


if __name__ == "__main__":
    main()

