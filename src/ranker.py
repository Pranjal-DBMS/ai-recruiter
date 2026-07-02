"""
Module 7 — Hybrid Ranking Engine
==================================
Combines the per-candidate features from features.py into one final_score
per candidate, applies hard filters (honeypot exclusion), and returns a
fully ranked DataFrame.

Formula
-------
    base_score =
        0.30 * semantic_score
      + 0.25 * title_tier_score
      + 0.20 * skill_score
      + 0.15 * experience_score
      + 0.10 * location_score

    final_score = base_score * behavioral_multiplier * red_flag_penalty

Why these weights (deviating from the brief's example weights)
-----------------------------------------------------------------
The brief's example weighted semantic_score highest (0.35) and treated
behavioral/role-similarity as small additive terms. Two changes, both
justified directly by this JD and this dataset:

1. title_tier_score gets a large weight (0.25) and is additive, not an
   afterthought — because EDA on the actual 100K-candidate pool shows only
   47 unique titles with a extremely clean tier structure (68% of
   candidates hold one of 12 titles with zero relevance to this role
   regardless of listed skills). Semantic similarity alone is exactly the
   trap the JD calls out: a Content Writer profile that mentions
   "AI-assisted content production" can score deceptively high on pure
   text similarity to an AI-engineering JD. title_tier_score is the
   correction.

2. behavioral_score is a MULTIPLIER, not an additive term. The JD is
   explicit: "a perfect-on-paper candidate who hasn't logged in for 6
   months and has a 5% recruiter response rate is ... not actually
   available. Down-weight them appropriately." An additive 0.10 weight
   can't meaningfully punish a dormant candidate who scores well
   everywhere else; a multiplier can. We map the [0,1] behavioral_score to
   a multiplier range of [0.5, 1.0] (never zero out a candidate on
   behavioral signals alone — availability can change) rather than [0,1]
   directly.

3. red_flag_penalty (title-chasing, consulting-only career, pure-research-
   only, non-NLP specialization, suspicious skill claims) is also
   multiplicative, for the same reason: these are exactly the JD's
   "explicitly do NOT want" list, and a candidate who trips one of these
   patterns shouldn't just lose a few additive points — they should be
   pushed meaningfully down the list even if their skills/title look
   strong on paper.

4. honeypot_score is a HARD FILTER, not a scoring term at all: candidates
   above the honeypot threshold are excluded from ranking entirely before
   scoring, per submission_spec.docx §7's explicit disqualification rule
   (>10% honeypot rate in top 100 -> disqualified). Best defense is to not
   let them compete for spots in the first place.

location_score (new, not in the original brief's example) — added because
the JD names specific preferred/acceptable cities and explicitly notes
"we don't sponsor work visas" for outside-India candidates; ignoring
location would rank strong non-India/non-relocating candidates above
weaker-but-locatable ones, which the JD would penalize in a real hire.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

WEIGHTS = {
    "semantic_score": 0.30,
    "title_tier_score": 0.25,
    "skill_score": 0.20,
    "experience_score": 0.15,
    "location_score": 0.10,
}

HONEYPOT_EXCLUSION_THRESHOLD = 0.5  # scores >= this are excluded pre-ranking


def compute_location_score(location: str, country: str, willing_to_relocate: bool, jd: dict) -> float:
    loc = (location or "").lower()
    ctry = (country or "").lower()

    if ctry != "india":
        return 0.3 if willing_to_relocate else 0.1

    preferred = [c.lower() for c in jd["locations_preferred"]]
    acceptable = [c.lower() for c in jd["locations_acceptable"]]

    if any(city in loc for city in preferred):
        return 1.0
    if any(city in loc for city in acceptable):
        return 0.8
    return 0.55 if willing_to_relocate else 0.4


def behavioral_multiplier(behavioral_score: float) -> float:
    """Map [0,1] behavioral_score to a [0.5, 1.0] multiplier."""
    return 0.5 + 0.5 * float(np.clip(behavioral_score, 0.0, 1.0))


def apply_hard_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Remove candidates whose honeypot_score exceeds the exclusion threshold."""
    before = len(df)
    filtered = df[df["honeypot_score"] < HONEYPOT_EXCLUSION_THRESHOLD].copy()
    excluded = before - len(filtered)
    if excluded:
        logger.info(
            "Excluded %d/%d candidates (%.1f%%) as suspected honeypots (honeypot_score >= %.2f)",
            excluded, before, 100 * excluded / before, HONEYPOT_EXCLUSION_THRESHOLD,
        )
    return filtered


def rank_candidates(df: pd.DataFrame, jd: dict) -> pd.DataFrame:
    """
    df must already have all feature columns from features.compute_all_features
    plus the raw redrob_signals column (for willing_to_relocate) and
    location/country. Returns df sorted best-first with `final_score`,
    `base_score`, and rank columns added.
    """
    df = apply_hard_filters(df)

    df["willing_to_relocate"] = df["redrob_signals"].apply(
        lambda s: bool((s or {}).get("willing_to_relocate", False))
    )
    df["location_score"] = df.apply(
        lambda r: compute_location_score(r["location"], r["country"], r["willing_to_relocate"], jd),
        axis=1,
    )

    df["base_score"] = sum(df[col] * w for col, w in WEIGHTS.items())

    df["behavioral_multiplier"] = df["behavioral_score"].apply(behavioral_multiplier)

    df["final_score"] = (
        df["base_score"] * df["behavioral_multiplier"] * df["red_flag_penalty"]
    )
    df["final_score"] = df["final_score"].clip(0.0, 1.0)

    df = df.sort_values(
        by=["final_score", "candidate_id"], ascending=[False, True]
    ).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)

    logger.info(
        "Ranked %d candidates. Score range: min=%.4f max=%.4f",
        len(df), df["final_score"].min(), df["final_score"].max(),
    )
    return df
