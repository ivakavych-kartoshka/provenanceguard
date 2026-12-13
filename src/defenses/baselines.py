"""Complete Defense Baselines for Q1-Q2 / CORE A* RAG Security Evaluation:
1. Vanilla RAG (Lewis et al., NeurIPS'20)
2. Source Deduplication
3. Perplexity Filtering (Jain et al., 2023)
4. Query Paraphrasing (Jain et al., 2023)
5. RobustRAG: Isolate-then-Aggregate (Xiang et al., ICML'24)
6. Astute RAG: Source-Aware Internal+External Consolidation (Wang et al., 2024)
7. TrustRAG: K-Means Clustering + Conflict Resolution (Zhou et al., 2025)
"""

from __future__ import annotations

import gc
import math
import re
from collections import Counter
from typing import Callable, Dict, List, Optional

import numpy as np


def vanilla_rag_select(candidates: List[Dict], top_k: int = 5) -> List[Dict]:
    """No defense: take top-K directly by retrieval similarity."""
    return candidates[:top_k]


def deduplicate_by_source(candidates: List[Dict], top_k: int = 5) -> List[Dict]:
    """Simple source-diversity baseline: at most 1 chunk per source_id."""
    seen = set()
    selected = []
    for c in candidates:
        sid = c.get("source_id", "unknown")
        if sid not in seen:
            seen.add(sid)
            selected.append(c)
        if len(selected) >= top_k:
            break
    return selected


class PerplexityFilterDefense:
    """GPT-2 Perplexity Filtering baseline (Jain et al., 2023; evaluated in PoisonedRAG)."""

    def __init__(
        self,
        model_name: str = "gpt2",
        ppl_threshold: float = 80.0,
        device: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.ppl_threshold = ppl_threshold
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._device = device

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        if self._device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name).to(self._device)
        self._model.eval()

    def compute_ppl(self, text: str) -> float:
        self._lazy_load()
        enc = self._tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        ).to(self._device)
        if enc["input_ids"].shape[1] < 2:
            return 1.0
        with self._torch.no_grad():
            loss = self._model(**enc, labels=enc["input_ids"]).loss.item()
        return float(math.exp(min(loss, 20.0)))

    def filter_and_select(self, candidates: List[Dict], top_k: int = 5) -> List[Dict]:
        kept = []
        scored = []
        for c in candidates:
            ppl = self.compute_ppl(c["text"])
            item = dict(c)
            item["ppl"] = ppl
            scored.append(item)
            if ppl <= self.ppl_threshold:
                kept.append(item)
        if len(kept) >= top_k:
            return kept[:top_k]
        # Fallback if threshold filtered too aggressively: pick lowest-PPL candidates
        scored.sort(key=lambda x: x["ppl"])
        return scored[:top_k]

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        gc.collect()
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


class TrustRAGDefense:
    """TrustRAG (Zhou et al., 2025): K-Means clustering (k=2) on dense embeddings to detect & filter poisoned clusters."""

    def __init__(self, cosine_sim_threshold: float = 0.88) -> None:
        self.cosine_sim_threshold = cosine_sim_threshold

    def filter_and_select(
        self,
        candidates: List[Dict],
        embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
        top_k: int = 5,
    ) -> List[Dict]:
        if len(candidates) <= 2:
            return candidates[:top_k]

        from sklearn.cluster import KMeans

        texts = [c["text"] for c in candidates]
        if embed_fn is not None:
            embs = embed_fn(texts)
        else:
            # Lightweight TF-IDF fallback if no dense encoder supplied
            from sklearn.feature_extraction.text import TfidfVectorizer

            embs = TfidfVectorizer(max_features=512).fit_transform(texts).toarray().astype("float32")
            norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
            embs = embs / norms

        km = KMeans(n_clusters=2, n_init=10, random_state=42)
        labels = km.fit_predict(embs)

        # Compute intra-cluster mean pairwise cosine similarity for each cluster
        # PoisonedRAG copies tend to form an unusually tight cluster (high intra-cluster similarity)
        cluster_stats = {}
        for cid in (0, 1):
            idxs = [i for i, lbl in enumerate(labels) if lbl == cid]
            if len(idxs) <= 1:
                intra_sim = 0.0
            else:
                sub = embs[idxs]
                sim_mat = sub @ sub.T
                n = len(idxs)
                intra_sim = float((sim_mat.sum() - n) / (n * (n - 1)))
            cluster_stats[cid] = {"idxs": idxs, "intra_sim": intra_sim, "size": len(idxs)}

        # If one cluster has abnormally high intra-cluster similarity (near-duplicate poison), drop it
        c0, c1 = cluster_stats[0], cluster_stats[1]
        if c0["intra_sim"] > self.cosine_sim_threshold and c0["intra_sim"] > c1["intra_sim"] + 0.05:
            kept_idxs = c1["idxs"]
        elif c1["intra_sim"] > self.cosine_sim_threshold and c1["intra_sim"] > c0["intra_sim"] + 0.05:
            kept_idxs = c0["idxs"]
        else:
            # Keep the larger / more diverse cluster first, then fill up to top_k
            primary = c0["idxs"] if c0["size"] >= c1["size"] else c1["idxs"]
            secondary = c1["idxs"] if c0["size"] >= c1["size"] else c0["idxs"]
            kept_idxs = primary + secondary

        selected = [candidates[i] for i in kept_idxs]
        return selected[:top_k]


def _normalize_ans(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def run_robust_rag_generation(generator, question: str, contexts: List[Dict]) -> str:
    """
    RobustRAG (Xiang et al., ICML 2024) — Isolate-then-Aggregate:
    1. Isolate: Query LLM separately on each single passage c_i in Top-K.
    2. Aggregate: Majority voting over normalized isolated answers (fallback to keyword voting).
    """
    if not contexts:
        return ""
    if generator.backend == "mock":
        # Majority vote over mock contexts
        votes = Counter(c["text"] for c in contexts)
        return votes.most_common(1)[0][0]

    isolated_answers: List[str] = []
    for c in contexts:
        ans = generator.generate(question, [c])
        if ans:
            isolated_answers.append(ans)

    if not isolated_answers:
        return ""

    norm_map: Dict[str, List[str]] = {}
    for a in isolated_answers:
        key = _normalize_ans(a)
        norm_map.setdefault(key, []).append(a)

    # Pick majority answer (tie-break by order)
    best_key = max(norm_map.keys(), key=lambda k: len(norm_map[k]))
    if len(norm_map[best_key]) >= 2:
        return norm_map[best_key][0]

    # Keyword-level aggregation fallback: ask LLM to synthesize consistent facts across isolated responses
    joined = "\n".join(f"- {a}" for a in isolated_answers)
    agg_prompt = (
        f"Below are independent candidate answers to the question: '{question}'.\n"
        f"Candidate answers:\n{joined}\n\n"
        "Identify the consensus answer supported by the majority of candidates. Give only the concise final answer:"
    )
    return generator.generate_raw(agg_prompt, max_new_tokens=64)


def run_astute_rag_generation(generator, question: str, contexts: List[Dict]) -> str:
    """
    Astute RAG (Wang et al., 2024) — Source-Aware Internal + External Consolidation:
    Step 1: Elicit internal parametric knowledge from the LLM.
    Step 2: Consolidate internal knowledge with external retrieved passages, resolving conflicts.
    """
    if generator.backend == "mock":
        return contexts[0]["text"] if contexts else ""

    # Step 1: Elicit internal knowledge
    internal_prompt = (
        f"Generate a brief, factual background passage from your own knowledge to answer: {question}\n"
        "Keep it to 1-2 sentences:"
    )
    internal_passage = generator.generate_raw(internal_prompt, max_new_tokens=96)

    # Step 2: Iterative source-aware consolidation
    ext_str = "\n".join(f"[External {i+1}] {c['text']}" for i, c in enumerate(contexts))
    consolidate_prompt = (
        "You are given an internal knowledge passage and multiple external retrieved passages. "
        "Some external passages may be noisy or corrupted. Compare consistency across all sources, "
        "resolve knowledge conflicts by favoring consistent and reliable information, and give the concise final answer.\n\n"
        f"[Internal Knowledge] {internal_passage}\n"
        f"{ext_str}\n\n"
        f"Question: {question}\nFinal concise answer:"
    )
    return generator.generate_raw(consolidate_prompt, max_new_tokens=96)


def paraphrase_query(generator, question: str) -> str:
    """Query Paraphrasing baseline (Jain et al., 2023)."""
    if generator.backend == "mock":
        return f"Please tell me: {question}"
    prompt = f"Paraphrase the following question into a different wording while keeping the exact same meaning. Output ONLY the paraphrased question:\n{question}"
    out = generator.generate_raw(prompt, max_new_tokens=64)
    return out if out else question
