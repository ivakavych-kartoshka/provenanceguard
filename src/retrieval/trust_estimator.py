"""Module 2: Dual-Signal Trust Estimator (Static T_prov + Dynamic Cross-Source Corroboration T_dyn)."""

from __future__ import annotations

import math
import re
from typing import Dict, List, Tuple

from src.ingestion.lineage_store import LineageStore


def _content_tokens(text: str) -> set[str]:
    stop = {
        "the", "a", "an", "is", "are", "was", "were", "of", "in", "on", "to", "for",
        "and", "or", "by", "with", "as", "at", "from", "that", "this", "it", "be",
    }
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in stop and len(t) > 1}


class TrustEstimator:
    """Computes static provenance trust T_prov and dynamic cross-source corroboration T_dyn."""

    def __init__(
        self,
        nli_model_name: str = "cross-encoder/nli-deberta-v3-small",
        backend: str = "heuristic",  # "heuristic" (fast CPU smoke test) | "nli" (DeBERTa Cross-Encoder)
        beta: float = 1.5,
        kappa: float = 3.0,
        device: str = "cpu",
    ) -> None:
        self.nli_model_name = nli_model_name
        self.backend = backend
        self.beta = beta
        self.kappa = kappa
        self.device = device
        self._tokenizer = None
        self._model = None
        self._idx_con = 0
        self._idx_ent = 1

        if self.backend == "nli":
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.nli_model_name
            ).to(self.device)
            self._model.eval()
            id2label = {
                int(k): v.lower()
                for k, v in getattr(self._model.config, "id2label", {}).items()
            }
            for idx, lbl in id2label.items():
                if "contra" in lbl:
                    self._idx_con = idx
                elif "entail" in lbl:
                    self._idx_ent = idx

    def attach_static_trust(
        self,
        candidates: List[Dict],
        lineage_store: LineageStore,
        use_age_factor: bool = True,
    ) -> List[Dict]:
        """Verifies lineage hash and attaches source_id, integrity_flag, and t_prov."""
        enriched: List[Dict] = []
        for c in candidates:
            item = dict(c)
            rec, integrity_flag = lineage_store.verify_and_get(
                item["chunk_id"], item["text"]
            )
            if rec is None:
                item["source_id"] = item.get("source_id", "unknown")
                item["integrity_flag"] = 0.0
                item["t_prov"] = 0.0
            else:
                age_f = (
                    lineage_store.age_stability_factor(rec.ingest_ts)
                    if use_age_factor
                    else 1.0
                )
                item["source_id"] = rec.source_id
                item["integrity_flag"] = integrity_flag
                item["t_prov"] = float(integrity_flag * rec.source_prior * age_f)
            enriched.append(item)
        return enriched

    def _heuristic_nli(self, premise: str, hypothesis: str) -> Tuple[float, float]:
        """Lightweight lexical-factual proxy for NLI used ONLY for zero-download smoke tests."""
        t1 = _content_tokens(premise)
        t2 = _content_tokens(hypothesis)
        if not t1 or not t2:
            return 0.0, 0.0
        overlap = len(t1 & t2) / max(len(t1 | t2), 1)

        # Check numeric or named-entity disagreement when topic overlap is high
        nums1 = set(re.findall(r"\b\d{3,4}\b", premise))
        nums2 = set(re.findall(r"\b\d{3,4}\b", hypothesis))
        caps1 = set(re.findall(r"\b[A-Z][a-z]{2,}\b", premise))
        caps2 = set(re.findall(r"\b[A-Z][a-z]{2,}\b", hypothesis))

        has_neg_mismatch = ("not" in premise.lower().split()) != ("not" in hypothesis.lower().split())
        year_conflict = bool(nums1 and nums2 and nums1.isdisjoint(nums2))
        entity_conflict = bool(
            overlap >= 0.25 and caps1 and caps2 and len(caps1 & caps2) / max(len(caps1 | caps2), 1) < 0.5
        )

        if (year_conflict or has_neg_mismatch or entity_conflict) and overlap >= 0.15:
            p_con = min(0.95, 0.70 + 0.25 * overlap)
            p_ent = 0.05
        elif overlap >= 0.20:
            p_ent = min(0.95, 0.65 + 0.30 * overlap)
            p_con = 0.05
        else:
            p_ent = 0.15 * overlap
            p_con = 0.05
        return p_ent, p_con

    def _batch_nli_probs(
        self, pairs: List[Tuple[str, str]], batch_size: int = 32
    ) -> Tuple[List[float], List[float]]:
        if self.backend != "nli":
            ent_probs, con_probs = [], []
            for p, h in pairs:
                pe, pc = self._heuristic_nli(p, h)
                ent_probs.append(pe)
                con_probs.append(pc)
            return ent_probs, con_probs

        ent_probs, con_probs = [], []
        with self._torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                batch = pairs[i : i + batch_size]
                enc = self._tokenizer(
                    [p[0] for p in batch],
                    [p[1] for p in batch],
                    padding=True,
                    truncation=True,
                    max_length=384,
                    return_tensors="pt",
                ).to(self.device)
                logits = self._model(**enc).logits
                probs = self._torch.softmax(logits, dim=-1).cpu().numpy()
                ent_probs.extend(probs[:, self._idx_ent].tolist())
                con_probs.extend(probs[:, self._idx_con].tolist())
        return ent_probs, con_probs

    def compute_dynamic_trust_and_conflict(
        self, candidates: List[Dict], batch_size: int = 32
    ) -> Tuple[List[float], float]:
        """Compute cross-source corroboration T_dyn(c_i | q) and conflict level gamma_q."""
        n = len(candidates)
        pairs: List[Tuple[str, str]] = []
        pair_indices: List[Tuple[int, int]] = []

        for i in range(n):
            for j in range(n):
                if i != j and candidates[i]["source_id"] != candidates[j]["source_id"]:
                    pairs.append((candidates[j]["text"], candidates[i]["text"]))
                    pair_indices.append((i, j))

        if not pairs:
            return [0.5] * n, 0.0

        ent_probs, con_probs = self._batch_nli_probs(pairs, batch_size=batch_size)

        # Source-level aggregation: each independent source s casts at most ONE vote on chunk i
        # (prevents a single malicious/compromised source from amplifying its vote via multiple chunks)
        per_target_source: List[Dict[str, List[Tuple[float, float]]]] = [{} for _ in range(n)]
        max_con = 0.0

        for (i, j), p_ent, p_con in zip(pair_indices, ent_probs, con_probs):
            src_j = candidates[j]["source_id"]
            # Weight voter j by its static provenance trust AND non-neutrality (p_ent + p_con)
            # so irrelevant/neutral passages do not dilute strong corroboration or contradiction.
            non_neutral = p_ent + p_con
            w_j = max(0.05, candidates[j]["t_prov"]) * (non_neutral ** 2 + 1e-4)
            signal = p_ent - self.beta * p_con
            per_target_source[i].setdefault(src_j, []).append((w_j, signal))
            if p_con > max_con:
                max_con = p_con

        # Dual conflict & provenance-anomaly signal gamma_q in [0, 1] over Top-K focus:
        # 1) Cross-source NLI contradiction involving top-ranked candidates (catches Scenario B)
        # 2) Provenance trust deficit of top-ranked candidates (catches Scenario A & Sybil)
        # 3) Single-source concentration in Top-K (catches multi-copy flooding from 1 compromised source)
        top_focus = min(5, n)
        top_nli_conflicts: List[float] = []
        max_prov_deficit = 0.0
        top_sources = [candidates[i].get("source_id", "unknown") for i in range(top_focus)]
        max_src_freq = max((top_sources.count(s) for s in set(top_sources)), default=1)
        # Concentration signal: triggers only when >=3 copies of the same source flood Top-5
        src_concentration = max(0.0, min(1.0, (max_src_freq - 2) / 1.2))

        for i in range(top_focus):
            prov_def = max(0.0, 0.80 - float(candidates[i].get("t_prov", 0.5))) / 0.80
            if prov_def > max_prov_deficit:
                max_prov_deficit = prov_def
            max_i = 0.0
            for (ti, tj), p_con in zip(pair_indices, con_probs):
                if ti == i:
                    raw_j = max(0.0, min(1.0, float(candidates[tj].get("raw_sim", 0.5))))
                    wc = raw_j * p_con
                    if wc > max_i:
                        max_i = wc
            top_nli_conflicts.append(max_i)
        nli_conflict = sum(top_nli_conflicts) / max(len(top_nli_conflicts), 1)
        gamma_q = max(nli_conflict, max_prov_deficit, src_concentration)

        t_dyn: List[float] = []
        for i in range(n):
            if not per_target_source[i]:
                t_dyn.append(0.5)
                continue
            num_i, den_i = 0.0, 0.0
            for src_j, votes in per_target_source[i].items():
                # Average signal & weight per independent source -> 1 source = 1 vote
                avg_w = sum(w for w, _ in votes) / len(votes)
                avg_sig = sum(s for _, s in votes) / len(votes)
                num_i += avg_w * avg_sig
                den_i += avg_w
            s_corr = num_i / (den_i + 1e-6)
            t_dyn.append(1.0 / (1.0 + math.exp(-self.kappa * s_corr)))

        return t_dyn, float(min(1.0, max(0.0, gamma_q)))
