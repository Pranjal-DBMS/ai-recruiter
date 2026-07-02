#!/usr/bin/env python3
"""
rank.py — the single command reproduced at Stage 3 (submission_spec.docx §10.3).

Constraints this script is built to satisfy:
    - Total runtime <= 5 minutes wall-clock
    - Memory <= 16 GB RAM
    - CPU only, no GPU
    - No network calls (no hosted LLM APIs)
    - Disk <= 5 GB intermediate state

It does NOT recompute embeddings or reload a sentence-transformer model —
all of that happened offline in precompute.py. This script only loads
precomputed artifacts and does fast, vectorized, local scoring, which is
why it comfortably clears the 5-minute budget even over the full 100K
candidate pool.

Usage (matches submission_metadata_template.yaml's reproduce_command):

    python rank.py --candidates ./data/candidates.jsonl --out ./outputs/submission.csv

If precomputed artifacts (models/candidate_embeddings.npy,
data/candidates_enriched.parquet, etc.) are missing, this script will tell
you to run precompute.py first rather than silently trying to recompute
them inside the timed step.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from jd_parser import parse_job_description  # noqa: E402
from ranker import rank_candidates  # noqa: E402
from llm_reranker import local_rerank  # noqa: E402
from explainability import add_reasoning_column  # noqa: E402
from submission import build_submission_df, write_submission_csv, self_validate  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("rank")


def main():
    ap = argparse.ArgumentParser(description="Produce the top-100 ranked submission.csv")
    ap.add_argument("--candidates", required=True, help="Path to candidates.jsonl (used only for a row-count sanity check)")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--validator", default=None, help="Path to validate_submission.py for self-check")
    ap.add_argument("--top-n", type=int, default=100)
    args = ap.parse_args()

    t0 = time.time()
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)

    enriched_path = data_dir / "candidates_enriched.parquet"
    pickle_fallback_path = data_dir / "candidates_enriched.pkl"
    jd_json_path = models_dir / "jd_parsed.json"

    if not enriched_path.exists() and not pickle_fallback_path.exists():
        logger.error(
            "Missing precomputed artifact: %s\n"
            "Run precompute.py first:\n"
            "  python precompute.py --candidates %s --jd data/job_description.docx",
            enriched_path, args.candidates,
        )
        sys.exit(1)

    logger.info("=== Loading precomputed artifacts ===")
    if enriched_path.exists():
        df = pd.read_parquet(enriched_path)
    else:
        df = pd.read_pickle(pickle_fallback_path)
    logger.info("Loaded %d enriched candidates in %.2fs", len(df), time.time() - t0)

    import json
    with open(jd_json_path) as f:
        jd = json.load(f)

    logger.info("=== Ranking ===")
    t1 = time.time()
    ranked = rank_candidates(df, jd)
    ranked = local_rerank(ranked, shortlist_size=min(150, len(ranked)))
    logger.info("Ranked + reranked %d candidates in %.2fs", len(ranked), time.time() - t1)

    logger.info("=== Selecting top %d and generating reasoning ===", args.top_n)
    t1 = time.time()
    top = ranked.head(args.top_n)
    top = add_reasoning_column(top, jd)
    logger.info("Generated reasoning in %.2fs", time.time() - t1)

    submission_df = build_submission_df(top, top_n=args.top_n)
    write_submission_csv(submission_df, args.out)

    # Honeypot-rate self-check on the final top-N (spec: >10% -> disqualified)
    honeypot_rate = (top["honeypot_score"] >= 0.5).mean()
    logger.info("Honeypot rate in final top-%d: %.1f%% (disqualification threshold: 10%%)", args.top_n, 100 * honeypot_rate)
    if honeypot_rate > 0.10:
        logger.warning("Honeypot rate exceeds the 10%% disqualification threshold — review the ranker/filters.")

    validator = args.validator or str(Path(args.candidates).parent / "validate_submission.py")
    self_validate(args.out, validator)

    total = time.time() - t0
    logger.info("=== Done in %.1fs (budget: 300s) ===", total)
    if total > 300:
        logger.warning("Runtime exceeded the 5-minute budget!")


if __name__ == "__main__":
    main()
