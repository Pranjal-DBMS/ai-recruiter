"""
Module 5 — Vector Search
=========================
Wraps a FAISS index over the candidate embedding matrix.

Why FAISS at all, if features.py scores every one of the 100K candidates
anyway (see ranker.py)? Two reasons:

1. Speed inside the 5-minute ranking-step budget: an exact brute-force
   cosine similarity against 100K x 384-dim vectors is fast (~tens of ms)
   with numpy alone, but `IndexFlatIP` gives us the same exactness with
   a clean, swappable interface if the candidate pool grows to a size
   where brute force numpy stops being trivial (e.g. millions of
   candidates in a real Redrob-scale deployment) — IndexIVFFlat / HNSW
   drop in without changing the calling code.
2. It's the recommended architecture in the brief and it's the honest
   answer for "how would this scale past 100K" in the Stage 5 interview.

We use inner product (`IndexFlatIP`) on L2-normalized vectors, which is
mathematically identical to cosine similarity.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class VectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self._index = None
        self._backend = None
        self._matrix = None  # fallback brute-force store

    def build(self, embeddings: np.ndarray):
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
        try:
            import faiss

            index = faiss.IndexFlatIP(self.dim)
            index.add(embeddings)
            self._index = index
            self._backend = "faiss"
            logger.info("Built FAISS IndexFlatIP with %d vectors (dim=%d)", index.ntotal, self.dim)
        except Exception as e:  # noqa: BLE001
            logger.warning("FAISS unavailable (%s); falling back to numpy brute-force search.", e)
            self._matrix = embeddings
            self._backend = "numpy"

    def search(self, query: np.ndarray, top_k: int = 500) -> tuple[np.ndarray, np.ndarray]:
        """Returns (scores, indices) of the top_k nearest candidates to query."""
        query = np.ascontiguousarray(query.astype(np.float32).reshape(1, -1))
        if self._backend == "faiss":
            scores, idx = self._index.search(query, top_k)
            return scores[0], idx[0]

        sims = (self._matrix @ query.T).ravel()
        top_k = min(top_k, len(sims))
        idx = np.argpartition(-sims, top_k - 1)[:top_k]
        idx = idx[np.argsort(-sims[idx])]
        return sims[idx], idx

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self._backend == "faiss":
            import faiss
            faiss.write_index(self._index, str(path))
        else:
            np.save(str(path) + ".npy", self._matrix)
        logger.info("Saved vector index (%s backend) to %s", self._backend, path)

    def load(self, path: str | Path):
        path = Path(path)
        try:
            import faiss
            self._index = faiss.read_index(str(path))
            self._backend = "faiss"
            logger.info("Loaded FAISS index from %s (%d vectors)", path, self._index.ntotal)
        except Exception:
            self._matrix = np.load(str(path) + ".npy")
            self._backend = "numpy"
            logger.info("Loaded numpy fallback index from %s.npy (%d vectors)", path, len(self._matrix))
