"""
Module 10 — Output Generator
==============================
Takes the ranked DataFrame, selects the top 100, and writes
submission.csv in the exact format required by submission_spec.docx:

    candidate_id,rank,score,reasoning

with rank 1-100 each exactly once, score non-increasing by rank, and ties
broken by candidate_id ascending (matching validate_submission.py's own
tie-break check).

This module also runs the official validator against its own output
before returning, so a broken submission is caught immediately in
`rank.py` rather than at upload time.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["candidate_id", "rank", "score", "reasoning"]


def build_submission_df(ranked_df: pd.DataFrame, top_n: int = 100) -> pd.DataFrame:
    top = ranked_df.head(top_n).copy()

    if len(top) < top_n:
        raise ValueError(
            f"Only {len(top)} candidates available after filtering — need {top_n}. "
            "Loosen the honeypot exclusion threshold or check upstream filtering."
        )

    # Round to the precision that will actually appear in the CSV BEFORE
    # sorting/tie-breaking. Sorting on full-precision final_score and only
    # rounding afterward can produce two adjacent rows whose *displayed*
    # scores are equal but whose candidate_id order doesn't satisfy the
    # ascending tie-break rule the validator checks against the rounded
    # (displayed) values.
    top["score_rounded"] = top["final_score"].round(4)
    top = top.sort_values(
        by=["score_rounded", "candidate_id"], ascending=[False, True]
    ).reset_index(drop=True)
    top["rank"] = range(1, len(top) + 1)

    out = pd.DataFrame({
        "candidate_id": top["candidate_id"],
        "rank": top["rank"].astype(int),
        "score": top["score_rounded"],
        "reasoning": top["reasoning"],
    })

    # Guard against a zero score floor collapsing distinct low-tail
    # candidates to identical scores, which the spec explicitly flags as
    # a common rejection ("All scores set to the same value").
    if out["score"].nunique() < min(20, len(out)):
        logger.warning(
            "Only %d unique scores across %d rows — consider whether the ranker is "
            "differentiating candidates enough in the tail.",
            out["score"].nunique(), len(out),
        )

    return out


def write_submission_csv(submission_df: pd.DataFrame, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(path, index=False, columns=REQUIRED_COLUMNS, encoding="utf-8")
    logger.info("Wrote submission CSV to %s (%d rows)", path, len(submission_df))


def self_validate(path: str | Path, validator_path: str | Path) -> bool:
    """
    Import and run the official validate_submission.py against our own
    output before declaring success. Returns True if valid.
    """
    validator_path = Path(validator_path)
    if not validator_path.exists():
        logger.warning("validate_submission.py not found at %s — skipping self-validation", validator_path)
        return True

    sys.path.insert(0, str(validator_path.parent))
    try:
        import importlib
        validator_module = importlib.import_module(validator_path.stem)
        importlib.reload(validator_module)
        errors = validator_module.validate_submission(str(path))
    finally:
        sys.path.pop(0)

    if errors:
        logger.error("Self-validation FAILED with %d issue(s):", len(errors))
        for e in errors:
            logger.error(" - %s", e)
        return False

    logger.info("Self-validation PASSED: %s conforms to submission_spec.docx", path)
    return True
