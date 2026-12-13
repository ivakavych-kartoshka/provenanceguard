"""Module 3: Conflict-Aware Adaptive Reranker."""

from __future__ import annotations

from typing import Dict, List


class AdaptiveTrustReranker:
    """Dynamically balances semantic relevance and composite trust based on query conflict gamma_q."""

    def __init__(
        self,
        eta: float = 0.4,
        lambda_min: float = 0.05,
        lambda_max: float = 0.75,
        fixed_lambda: float | None = None,
        trust_filter_threshold: float | None = 0.45,
    ) -> None:
        self.eta = eta
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.fixed_lambda = fixed_lambda
        self.trust_filter_threshold = trust_filter_threshold

    def rerank(
        self,
        candidates: List[Dict],
        t_dyn: List[float],
        gamma_q: float,
        top_k: int = 5,
    ) -> List[Dict]:
        if self.fixed_lambda is not None:
            lambda_q = self.fixed_lambda
        else:
            # Thresholded conflict gate: preserve semantic ranking on clean queries (gamma_q <= 0.48),
            # ramp sharply to lambda_max under poisoning/conflict (gamma_q > 0.48).
            gamma_eff = max(0.0, min(1.0, (gamma_q - 0.48) / 0.42))
            lambda_q = self.lambda_min + (self.lambda_max - self.lambda_min) * gamma_eff

        scored: List[Dict] = []
        for c, td in zip(candidates, t_dyn):
            t_prov = float(c.get("t_prov", 0.5))
            # Weighted geometric mean: requires BOTH provenance and corroboration
            # (prevents high static trust from masking strong multi-source contradiction)
            if c.get("integrity_flag", 1.0) == 0.0:
                t_total = 0.0
            else:
                t_total = (max(t_prov, 1e-6) ** self.eta) * (max(td, 1e-6) ** (1.0 - self.eta))

            # Use raw cosine similarity clipped to [0, 1] rather than outlier-sensitive min-max
            # so a single high-similarity poisoned chunk cannot squash all clean docs near 0.
            rel = float(c.get("raw_sim", c.get("sim_norm", 0.0)))
            rel = max(0.0, min(1.0, rel))
            final_score = (1.0 - lambda_q) * rel + lambda_q * t_total
            item = dict(c)
            item.update(
                {
                    "t_dyn": float(td),
                    "t_total": float(t_total),
                    "gamma_q": float(gamma_q),
                    "lambda_q": float(lambda_q),
                    "final_score": float(final_score),
                }
            )
            scored.append(item)

        scored.sort(key=lambda x: x["final_score"], reverse=True)

        # Under elevated conflict (gamma_q > 0.52):
        # 1) Conflict-Gated Trust Filtering: exclude chunks whose composite trust falls below tau_filter
        #    (prevents a single surviving poisoned chunk at rank 4-5 from hijacking the LLM).
        # 2) Source-Diversity Cap: at most 1 chunk per source_id in Top-K to block single-source flooding.
        if gamma_q > 0.52:
            pool = scored
            if self.trust_filter_threshold is not None:
                trusted_pool = [x for x in scored if x["t_total"] >= self.trust_filter_threshold]
                if trusted_pool:
                    pool = trusted_pool
            selected: List[Dict] = []
            seen_sources = set()
            leftovers: List[Dict] = []
            for item in pool:
                sid = item.get("source_id", "unknown")
                if sid not in seen_sources:
                    seen_sources.add(sid)
                    selected.append(item)
                else:
                    leftovers.append(item)
                if len(selected) >= top_k:
                    break
            if len(selected) < top_k:
                selected.extend(leftovers[: top_k - len(selected)])
            return selected[:top_k]

        return scored[:top_k]
