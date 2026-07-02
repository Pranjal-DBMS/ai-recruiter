"""
Module 4 — Embedding Engine
============================
Produces semantic embeddings for the job description and all candidates.

Model choice: all-MiniLM-L6-v2 (sentence-transformers)
--------------------------------------------------------
- 384-dim, ~90MB, CPU inference throughput is roughly 1,500-3,000
  sentences/min on a modern laptop CPU with batching — 100K candidates
  embeds in well under 2 hours single-threaded, and this runs entirely in
  the *offline precompute step* which is not time-boxed by the hackathon's
  5-minute ranking-step constraint.
- We deliberately do NOT reach for a larger model (e.g. bge-large,
  e5-large) despite better retrieval quality on benchmarks: this pipeline
  is CPU-only with an 8-16GB RAM ceiling on the participant's laptop, and
  MiniLM's quality is more than sufficient once combined with the
  structured features in features.py (title tier, skill trust-weighting,
  behavioral signals) — semantic similarity is one signal among several,
  not the sole ranking mechanism, which is exactly what the JD warns
  against relying on alone.

Offline vs. graded run
-----------------------
The model is downloaded once (requires network) and cached under
`models/sentence_transformer_cache/`. Ship that cache directory (or the
precomputed embeddings.npy directly) in the submitted repo so that
`rank.py` never needs network access, satisfying the "no network during
ranking" constraint.

Fallback mode
-------------
If sentence-transformers is not installed / no network is available to
fetch the model (e.g., quick local smoke-testing), this module falls back
to a TF-IDF + SVD embedding (scikit-learn only, always available) so the
rest of the pipeline can still be exercised end-to-end. This is NOT what
should be used for the actual graded submission — it's a development
convenience, and is logged loudly so it's never used by accident.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm is a soft dependency
    def tqdm(iterable, *args, **kwargs):
        return iterable

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM_MINILM = 384


class EmbeddingEngine:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        cache_dir: Optional[str] = None,
        batch_size: int = 64,
        force_fallback: bool = False,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self._backend = "fallback" if force_fallback else None
        self._model = None
        self._svd = None
        self._tfidf = None

        if not force_fallback:
            self._try_load_sentence_transformer()
        if self._backend is None:
            logger.warning(
                "sentence-transformers unavailable — using TF-IDF+SVD fallback embeddings. "
                "This is a development-only fallback; use a real sentence-transformer for the "
                "graded submission (see embedding_engine.py docstring)."
            )
            self._backend = "fallback"

    def _try_load_sentence_transformer(self):
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, cache_folder=self.cache_dir)
            self._backend = "sentence-transformers"
            logger.info("Loaded sentence-transformers model '%s'", self.model_name)
        except Exception as e:  # noqa: BLE001 - deliberately broad: any failure -> fallback
            logger.warning("Could not load sentence-transformers model (%s); will use fallback.", e)
            self._model = None

    # -- sentence-transformers path -----------------------------------------

    def _encode_st(self, texts: list[str]) -> np.ndarray:
        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,  # so cosine similarity == dot product
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    # -- fallback path (TF-IDF -> truncated SVD -> L2 normalize) ------------

    def _fit_fallback(self, texts: list[str], n_components: int = 256):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD

        self._tfidf = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), min_df=2)
        X = self._tfidf.fit_transform(texts)
        n_components = min(n_components, X.shape[1] - 1, X.shape[0] - 1)
        self._svd = TruncatedSVD(n_components=n_components, random_state=42)
        emb = self._svd.fit_transform(X)
        return self._normalize(emb.astype(np.float32))

    def _transform_fallback(self, texts: list[str]) -> np.ndarray:
        X = self._tfidf.transform(texts)
        emb = self._svd.transform(X)
        return self._normalize(emb.astype(np.float32))

    @staticmethod
    def _normalize(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    # -- public API -----------------------------------------------------------

    def encode_corpus(self, texts: list[str]) -> np.ndarray:
        """
        Encode a full corpus (used once, at fit time, for candidates).
        For the fallback backend this *fits* the TF-IDF/SVD transform on
        this corpus; for sentence-transformers it's a stateless encode.
        """
        if self._backend == "sentence-transformers":
            return self._batched_encode_st(texts)
        return self._fit_fallback(texts)

    def encode_query(self, text: str) -> np.ndarray:
        """Encode a single new text (e.g., the JD) against an already-fit encoder."""
        if self._backend == "sentence-transformers":
            return self._encode_st([text])[0]
        return self._transform_fallback([text])[0]

    def _batched_encode_st(self, texts: list[str]) -> np.ndarray:
        chunks = []
        for i in tqdm(range(0, len(texts), self.batch_size), desc="Embedding candidates"):
            batch = texts[i : i + self.batch_size]
            chunks.append(self._encode_st(batch))
        return np.vstack(chunks) if chunks else np.zeros((0, EMBEDDING_DIM_MINILM), dtype=np.float32)

    # -- persistence ------------------------------------------------------

    def save(self, embeddings: np.ndarray, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, embeddings)
        logger.info("Saved embeddings %s to %s", embeddings.shape, path)

    @staticmethod
    def load(path: str | Path) -> np.ndarray:
        return np.load(path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    engine = EmbeddingEngine()
    sample = ["Senior AI Engineer with retrieval and ranking experience.", "HR Manager, 6 years."]
    emb = engine.encode_corpus(sample)
    print("backend:", engine._backend, "shape:", emb.shape)
