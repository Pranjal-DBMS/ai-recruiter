"""
Module 8 — Reranker (LOCAL ONLY — deliberately NOT an LLM API call)
=======================================================================
IMPORTANT — this module intentionally deviates from the original brief.

The original brief asked for an LLM API reranker over the top 100
candidates. submission_spec.docx §3 explicitly forbids this for the
graded ranking step:

    "You CANNOT, during the ranking step: Call hosted LLM APIs ... Network
    Off — your ranking code must not make external API calls (no OpenAI,
    Anthropic, Cohere, Gemini, or any hosted LLM service)."

Calling an LLM per-candidate also wouldn't fit the 5-minute / no-GPU
budget even with a local model of meaningful quality, and the spec says
so directly: "running an LLM call for each of 100,000 candidates will not
fit the 5-minute CPU budget, even if the model runs locally."

So this module does what an LLM reranker is actually *for* — catching
things pure feature scores miss, like hidden transferable skills — using
fast, deterministic, local text-pattern matching over the small shortlist
(~150 candidates) that reach this stage. No network calls, no model
inference beyond what embedding_engine.py already computed offline. This
keeps the design honest about the compute budget while still doing the
qualitative reasoning step the brief wanted.

What it catches
----------------
1. Hidden transferable skills: career_history descriptions that mention
   production ML/retrieval/ranking work even when the candidate's current
   title or skills list undersells it (e.g. a "Backend Engineer" whose
   career history describes building "feature pipelines" for a
   recommendation system, or a data engineer who mentions "Kaggle
   competitions" and "fine-tuning small models").
2. False positives on title alone: a title-tier-4/5 title whose career
   history descriptions never actually mention retrieval/ranking/ML
   production work (title inflation without substance).
3. JD-specific evidence: explicit mentions of production deployment,
   embedding drift, index refresh, evaluation frameworks (NDCG/MRR/A-B
   testing) in career history — the exact things the JD says define a
   real fit versus a keyword match.

The output is a bounded nudge (+/- up to 0.08 on final_score) applied only
within the shortlist, not a full re-scoring — this keeps it auditable and
prevents it from overriding the primary ranker's structured signal.
"""

from __future__ import annotations

import logging
import re

import pandas as pd

from utils import safe_list

logger = logging.getLogger(__name__)

# Text evidence of genuine production ML/retrieval/ranking work, used to
# find "hidden transferable skills" that a skills-list match would miss.
POSITIVE_EVIDENCE_PATTERNS = [
    r"\bembedding\b", r"\bembeddings\b", r"\bvector search\b", r"\bvector database\b",
    r"\bretrieval\b", r"\branking\b", r"\brecommendation system\b", r"\bsemantic search\b",
    r"\bhybrid search\b", r"\bfine-?tun(e|ing)\b", r"\bNDCG\b", r"\bMRR\b", r"\bA/B test",
    r"\bproduction\b.{0,40}\b(deploy|model|pipeline|system)", r"\bindex refresh\b",
    r"\bembedding drift\b", r"\bFAISS\b", r"\bfeature pipeline", r"\bmatching system\b",
]

# Evidence of a title that outpaces substance — an ML/AI title whose
# career history reads generic, with none of the above evidence anywhere.
GENERIC_DESCRIPTION_PATTERN = re.compile(
    r"\b(managed|coordinated|led meetings|stakeholder|process improvement)\b", re.IGNORECASE
)

_positive_re = re.compile("|".join(POSITIVE_EVIDENCE_PATTERNS), re.IGNORECASE)


def _count_evidence_hits(career_history: list[dict]) -> int:
    text = " ".join((job.get("description") or "") for job in career_history)
    return len(_positive_re.findall(text))


def local_rerank(df: pd.DataFrame, shortlist_size: int = 150) -> pd.DataFrame:
    """
    Apply a bounded local-evidence nudge to the top `shortlist_size`
    candidates by final_score, then re-sort. Only touches the shortlist —
    candidates outside it are untouched, so this can't promote a
    low-scoring candidate into contention out of nowhere; it only
    reorders among already-strong candidates.
    """
    df = df.copy()
    df["rerank_adjustment"] = 0.0

    shortlist_idx = df.nlargest(min(shortlist_size, len(df)), "final_score").index

    for idx in shortlist_idx:
        row = df.loc[idx]
        career_history = safe_list(row.get("career_history"))
        evidence_hits = _count_evidence_hits(career_history)

        title_tier = row.get("title_tier_score", 0.0)

        adjustment = 0.0

        # Hidden transferable skill: title tier is mediocre (adjacent role,
        # tier 1-2) but career history has strong direct evidence of the
        # exact work this JD needs. Nudge up.
        if title_tier <= 0.5 and evidence_hits >= 3:
            adjustment += min(0.08, 0.02 * evidence_hits)

        # Title inflation: title tier is high (4-5) but career history has
        # essentially no supporting evidence anywhere. Nudge down — likely
        # a keyword-stuffed profile riding on title alone.
        if title_tier >= 0.8 and evidence_hits == 0:
            adjustment -= 0.06

        df.loc[idx, "rerank_adjustment"] = adjustment

    df["final_score"] = (df["final_score"] + df["rerank_adjustment"]).clip(0.0, 1.0)
    df = df.sort_values(
        by=["final_score", "candidate_id"], ascending=[False, True]
    ).reset_index(drop=True)
    df["rank"] = range(1, len(df) + 1)

    n_adjusted = (df["rerank_adjustment"] != 0.0).sum()
    logger.info("Local reranker adjusted %d/%d shortlisted candidates", n_adjusted, len(shortlist_idx))
    return df
