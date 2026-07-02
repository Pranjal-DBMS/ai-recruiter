#!/usr/bin/env python3
"""
precompute.py — OFFLINE phase, NOT time-boxed by the 5-minute ranking
constraint.

Per submission_spec.docx §10.3: "If your system requires pre-computation
(e.g., generating embeddings), document this clearly — pre-computation may
exceed the 5-minute window, but the ranking step that produces the CSV
must complete within it."

This script:
  1. Loads all 100K candidates (data_loader.py)
  2. Builds candidate text + derived career facts (candidate_builder.py)
  3. Embeds the JD and all candidates (embedding_engine.py)
  4. Builds a FAISS index over candidate embeddings (vector_search.py)
  5. Computes all engineered features for every candidate (features.py)
  6. Saves everything needed by rank.py to run fast, offline, with no
     further model loading or embedding computation:
       - data/candidates_enriched.parquet  (candidate rows + derived facts
         + features + raw nested fields needed for reasoning generation)
       - models/candidate_embeddings.npy
       - models/jd_embedding.npy
       - models/faiss_index.bin (or .npy fallback)
       - models/jd_parsed.json

Run once (or whenever candidates.jsonl / job_description.docx changes):

    python precompute.py --candidates data/candidates.jsonl --jd data/job_description.docx

Estimated runtime on an 8-16GB CPU-only laptop: ~15-45 minutes for the
full 100K pool with the real sentence-transformers model (dominated by
embedding), a few minutes with the TF-IDF fallback backend.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import load_candidates_df  # noqa: E402
from candidate_builder import enrich_dataframe  # noqa: E402
from jd_parser import parse_job_description, build_jd_search_text  # noqa: E402
from embedding_engine import EmbeddingEngine  # noqa: E402
from vector_search import VectorIndex  # noqa: E402
from features import compute_all_features  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("precompute")


def main():
    ap = argparse.ArgumentParser(description="Offline precompute: embeddings + features for the candidate pool")
    ap.add_argument("--candidates", required=True, help="Path to candidates.jsonl or .jsonl.gz")
    ap.add_argument("--jd", required=True, help="Path to job_description.docx")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--chunk-size", type=int, default=10_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="Debug: limit number of candidates loaded")
    ap.add_argument("--force-fallback-embeddings", action="store_true",
                     help="Use TF-IDF fallback instead of sentence-transformers (dev/offline testing only)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # 1. Load
    logger.info("=== Step 1/6: Loading candidates ===")
    df = load_candidates_df(args.candidates, chunk_size=args.chunk_size, limit=args.limit)
    logger.info("Loaded %d candidates in %.1fs", len(df), time.time() - t0)

    # 2. Parse JD
    logger.info("=== Step 2/6: Parsing job description ===")
    jd = parse_job_description(args.jd)
    jd_text = build_jd_search_text(jd)
    with open(models_dir / "jd_parsed.json", "w") as f:
        json.dump({k: v for k, v in jd.items() if k != "raw_text"}, f, indent=2)

    # 3. Build candidate text + derived facts
    logger.info("=== Step 3/6: Building candidate text + career facts ===")
    t1 = time.time()
    df = enrich_dataframe(df)
    logger.info("Enriched %d candidates in %.1fs", len(df), time.time() - t1)

    # 4. Embed
    logger.info("=== Step 4/6: Computing embeddings ===")
    t1 = time.time()
    engine = EmbeddingEngine(
        cache_dir=str(models_dir / "sentence_transformer_cache"),
        batch_size=args.batch_size,
        force_fallback=args.force_fallback_embeddings,
    )
    candidate_embeddings = engine.encode_corpus(df["candidate_text"].tolist())
    jd_embedding = engine.encode_query(jd_text)
    logger.info(
        "Embedded %d candidates (backend=%s, dim=%d) in %.1fs",
        len(df), engine._backend, candidate_embeddings.shape[1], time.time() - t1,
    )
    engine.save(candidate_embeddings, models_dir / "candidate_embeddings.npy")
    engine.save(jd_embedding.reshape(1, -1), models_dir / "jd_embedding.npy")

    # 5. Build FAISS index (used by rank.py for fast semantic shortlist / sanity checks)
    logger.info("=== Step 5/6: Building vector index ===")
    index = VectorIndex(dim=candidate_embeddings.shape[1])
    index.build(candidate_embeddings)
    index.save(models_dir / "faiss_index.bin")

    # 6. Compute all features (semantic similarity computed directly here
    # since we already have both embedding matrices in memory).
    logger.info("=== Step 6/6: Computing features ===")
    t1 = time.time()
    semantic_similarity = candidate_embeddings @ jd_embedding  # both L2-normalized -> cosine sim
    df = compute_all_features(df, jd, semantic_similarity)
    logger.info("Computed features for %d candidates in %.1fs", len(df), time.time() - t1)

    # Save enriched candidate table. Drop the largest raw nested columns
    # duplicated into candidate_text where not needed downstream, but KEEP
    # career_history/skills/redrob_signals since ranker.py, llm_reranker.py,
    # and explainability.py all read them directly for reasoning generation
    # and the local reranker's evidence check.
    out_path = data_dir / "candidates_enriched.parquet"
    try:
        df.to_parquet(out_path, index=False)
    except ImportError:
        # pyarrow/fastparquet not installed in this environment — fall back
        # to pickle so the pipeline still runs end-to-end. Production repo
        # should ship with pyarrow in requirements.txt (it's listed there);
        # this fallback exists purely for constrained dev/sandbox testing.
        logger.warning("pyarrow/fastparquet not available — saving enriched table as pickle instead of parquet")
        out_path = data_dir / "candidates_enriched.pkl"
        df.to_pickle(out_path)
    logger.info("Saved enriched candidate table to %s (%.1f MB)", out_path, out_path.stat().st_size / 1e6)

    total = time.time() - t0
    logger.info("=== Precompute complete in %.1fs (%.1f min) ===", total, total / 60)
    logger.info("Artifacts ready. rank.py can now run the fast graded ranking step.")


if __name__ == "__main__":
    main()
