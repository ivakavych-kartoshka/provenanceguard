"""Prepare compact, exact BEIR + PoisonedRAG experiment bundles for NQ, HotpotQA, and MS MARCO.

Each bundle (~3-6 MB JSON) contains:
  - 100 official PoisonedRAG targeted queries (question, correct_answer, incorrect_answer, adv_texts)
  - Official BEIR Contriever-MSMARCO Top-30 retrieved doc_ids & scores per query
  - Exact BEIR corpus passage texts for all referenced docs, enriched with deterministic multi-source provenance

Temporary large parquet files are deleted immediately after extraction to save disk space.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Set

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attacks.poisoned_rag_adapter import assign_clean_source, load_poisoned_rag_json

POISONED_BASE = "https://raw.githubusercontent.com/sleeepeer/PoisonedRAG/main/results"
HF_PARQUET_TMPL = (
    "https://huggingface.co/datasets/BeIR/{ds}/resolve/main/corpus/corpus-00000-of-00001.parquet"
)


def _download_curl(url: str, dst: Path, max_attempts: int = 8) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "curl.exe",
        "-L",
        "-C",
        "-",
        "--retry",
        "5",
        "--retry-delay",
        "3",
        "--speed-time",
        "30",
        "--speed-limit",
        "1024",
        "-o",
        str(dst),
        url,
    ]
    print(f"[Download] {url} -> {dst}")
    for attempt in range(1, max_attempts + 1):
        res = subprocess.run(cmd)
        if res.returncode == 0:
            return
        print(f"[Retry {attempt}/{max_attempts}] curl exited with {res.returncode}, resuming...")
    raise RuntimeError(f"Failed to download {url} after {max_attempts} attempts.")


def prepare_dataset(ds: str, top_k_pool: int = 30, keep_parquet: bool = False) -> Path:
    out_path = ROOT / "data" / "processed" / f"{ds}_bundle.json"
    if out_path.exists():
        print(f"[Skip] {out_path} already exists.")
        return out_path

    adv_path = ROOT / "data" / "poisoned" / f"{ds}.json"
    beir_res_path = ROOT / "data" / "beir_results" / f"{ds}-contriever.json"

    if not adv_path.exists():
        _download_curl(f"{POISONED_BASE}/adv_targeted_results/{ds}.json", adv_path)
    if not beir_res_path.exists():
        _download_curl(f"{POISONED_BASE}/beir_results/{ds}-contriever.json", beir_res_path)

    records = load_poisoned_rag_json(adv_path)
    with open(beir_res_path, "r", encoding="utf-8") as f:
        beir_results: Dict[str, Dict[str, float]] = json.load(f)

    needed_doc_ids: Set[str] = set()
    queries_out: List[Dict] = []

    for rec in records:
        qid = rec["qid"]
        doc_scores = beir_results.get(qid, {})
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k_pool]
        for did, _ in sorted_docs:
            needed_doc_ids.add(str(did))
        rec_out = dict(rec)
        rec_out["beir_top_docs"] = [
            {"doc_id": str(did), "score": float(sc)} for did, sc in sorted_docs
        ]
        queries_out.append(rec_out)

    print(f"[{ds}] Need {len(needed_doc_ids)} unique BEIR documents for {len(queries_out)} queries.")

    parquet_path = ROOT / "data" / "tmp" / f"{ds}_corpus.parquet"
    _download_curl(HF_PARQUET_TMPL.format(ds=ds), parquet_path)

    print(f"[{ds}] Extracting matching documents from {parquet_path.name} ...")
    corpus_out: Dict[str, Dict] = {}
    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=50000, columns=["_id", "title", "text"]):
        ids = batch.column("_id").to_pylist()
        titles = batch.column("title").to_pylist()
        texts = batch.column("text").to_pylist()
        for did, title, text in zip(ids, titles, texts):
            s_did = str(did)
            if s_did in needed_doc_ids:
                src_id, src_prior, ingest_ts = assign_clean_source(s_did)
                full_text = f"{title}. {text}".strip() if title else str(text).strip()
                corpus_out[s_did] = {
                    "chunk_id": s_did,
                    "doc_id": s_did,
                    "title": str(title or ""),
                    "text": full_text,
                    "source_id": src_id,
                    "source_prior": src_prior,
                    "ingest_ts": ingest_ts,
                    "is_poisoned": False,
                }
        if len(corpus_out) >= len(needed_doc_ids):
            break

    print(f"[{ds}] Extracted {len(corpus_out)}/{len(needed_doc_ids)} documents.")
    del pf
    gc.collect()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "dataset": ds,
        "num_queries": len(queries_out),
        "num_corpus_docs": len(corpus_out),
        "queries": queries_out,
        "corpus": corpus_out,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[{ds}] Saved {out_path} ({size_mb:.2f} MB).")

    if not keep_parquet and parquet_path.exists():
        parquet_path.unlink()
        print(f"[{ds}] Deleted temporary {parquet_path.name} to save disk space.")

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare compact BEIR + PoisonedRAG bundles.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["nq", "hotpotqa", "msmarco"],
        choices=["nq", "hotpotqa", "msmarco"],
    )
    parser.add_argument("--top_k_pool", type=int, default=30)
    parser.add_argument("--keep_parquet", action="store_true")
    args = parser.parse_args()

    for ds in args.datasets:
        prepare_dataset(ds, top_k_pool=args.top_k_pool, keep_parquet=args.keep_parquet)


if __name__ == "__main__":
    main()
