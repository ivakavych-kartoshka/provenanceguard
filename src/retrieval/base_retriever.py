"""Dense Retriever wrapper supporting SentenceTransformers+FAISS (with GPU & disk cache) and TF-IDF fallback."""

from __future__ import annotations

import gc
import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _auto_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class DenseRetriever:
    """Retrieves top-M candidate chunks with normalized relevance scores in [0, 1]."""

    def __init__(
        self,
        model_name: str = "facebook/contriever-msmarco",
        backend: str = "tfidf",  # "tfidf" | "dense"
        device: str = "auto",
        cache_dir: Optional[str | Path] = None,
        batch_size: int = 64,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        self.device = _auto_device(device)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.batch_size = batch_size
        self.chunks: List[Dict] = []
        self._encoder = None
        self._faiss_index = None
        self._embeddings: Optional[np.ndarray] = None
        self._idf: Dict[str, float] = {}
        self._tfidf_vecs: List[Dict[str, float]] = []

        if self.backend == "dense":
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.model_name, device=self.device)

    def _corpus_fingerprint(self, chunks: List[Dict]) -> str:
        h = hashlib.sha256()
        h.update(self.model_name.encode("utf-8"))
        h.update(str(len(chunks)).encode("utf-8"))
        for c in chunks[:50] + chunks[-50:]:
            h.update(str(c.get("chunk_id", "")).encode("utf-8"))
            h.update(str(len(c.get("text", ""))).encode("utf-8"))
        return h.hexdigest()[:16]

    def encode_texts(self, texts: List[str]) -> np.ndarray:
        if self.backend != "dense" or self._encoder is None:
            raise RuntimeError("encode_texts requires backend='dense'.")
        return self._encoder.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 256,
        ).astype("float32")

    def build_index(self, chunks: List[Dict], cache_tag: Optional[str] = None) -> None:
        """Index a list of chunk dicts with at least {'chunk_id', 'text'}."""
        self.chunks = list(chunks)
        texts = [c["text"] for c in self.chunks]

        if self.backend == "dense":
            import faiss

            embeddings = None
            cache_file = None
            if self.cache_dir is not None:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                tag = cache_tag or self._corpus_fingerprint(self.chunks)
                safe_model = re.sub(r"[^a-zA-Z0-9_-]+", "_", self.model_name)
                cache_file = self.cache_dir / f"{safe_model}_{tag}.npy"
                if cache_file.exists():
                    loaded = np.load(cache_file)
                    if loaded.shape[0] == len(texts):
                        embeddings = loaded.astype("float32")

            if embeddings is None:
                embeddings = self.encode_texts(texts)
                if cache_file is not None:
                    np.save(cache_file, embeddings)

            self._embeddings = embeddings
            dim = embeddings.shape[1]
            self._faiss_index = faiss.IndexFlatIP(dim)
            self._faiss_index.add(embeddings)
        else:
            doc_tokens = [_tokenize(t) for t in texts]
            n_docs = max(len(doc_tokens), 1)
            df = Counter()
            for toks in doc_tokens:
                for tok in set(toks):
                    df[tok] += 1
            self._idf = {
                tok: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0
                for tok, cnt in df.items()
            }
            self._tfidf_vecs = [self._to_tfidf(toks) for toks in doc_tokens]

    def _to_tfidf(self, tokens: List[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        vec = {tok: (cnt * self._idf.get(tok, 1.0)) for tok, cnt in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) + 1e-12
        return {k: v / norm for k, v in vec.items()}

    def search(self, query: str, top_m: int = 15) -> List[Dict]:
        if not self.chunks:
            return []
        k = min(top_m, len(self.chunks))

        if self.backend == "dense":
            q_emb = self.encode_texts([query])
            scores, indices = self._faiss_index.search(q_emb, k)
            raw_pairs = [
                (int(idx), float(sc))
                for idx, sc in zip(indices[0], scores[0])
                if idx >= 0
            ]
        else:
            q_vec = self._to_tfidf(_tokenize(query))
            scored = []
            for idx, d_vec in enumerate(self._tfidf_vecs):
                dot = sum(q_vec[t] * d_vec[t] for t in q_vec if t in d_vec)
                scored.append((idx, float(dot)))
            scored.sort(key=lambda x: x[1], reverse=True)
            raw_pairs = scored[:k]

        if not raw_pairs:
            return []

        vals = np.array([s for _, s in raw_pairs], dtype=np.float64)
        vmin, vmax = float(vals.min()), float(vals.max())
        denom = (vmax - vmin) if (vmax - vmin) > 1e-8 else 1.0

        results: List[Dict] = []
        for idx, raw_score in raw_pairs:
            item = dict(self.chunks[idx])
            item["raw_sim"] = raw_score
            item["sim_norm"] = (
                (raw_score - vmin) / denom if (vmax - vmin) > 1e-8 else max(0.0, min(1.0, raw_score))
            )
            results.append(item)
        return results

    def unload(self) -> None:
        self._encoder = None
        self._faiss_index = None
        self._embeddings = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
