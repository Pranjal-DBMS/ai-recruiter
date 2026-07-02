"""
Module 3 — Candidate Text Generator (+ derived career facts)
==============================================================
Two responsibilities, kept together because they both walk the same
nested `career_history` / `skills` structures once:

1. `build_candidate_text` — collapse a candidate's profile, skills,
   education, and career history into one dense string for embedding.
2. `derive_career_facts` — pull out numeric/boolean facts (tenure pattern,
   consulting-only flag, research-only flag, total employers, current-role
   tenure) that features.py needs but that are expensive to recompute
   from raw JSON repeatedly. Computed once per candidate here.

Doing this in a single pass over career_history matters at 100K rows:
looping the same nested list twice (once for text, once for facts) roughly
doubles this module's wall time for no benefit.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any

from utils import safe_dict, safe_list

logger = logging.getLogger(__name__)

CONSULTING_FIRMS = {
    "tcs", "tata consultancy services", "infosys", "wipro", "accenture",
    "cognizant", "capgemini",
}

NON_NLP_TERMS = {"computer vision", "speech recognition", "robotics", "cv pipeline"}


def _parse_date(s: Any) -> date | None:
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def build_candidate_text(row: dict) -> str:
    """
    Compose the searchable text blob for one candidate. Weighted so that
    headline/summary/current role show up first (embedding models and
    dense retrieval tend to weight earlier tokens more under mean-pooling
    with truncation), followed by career history descriptions (richest
    signal for "did they actually do this work"), then skills/education.
    """
    parts: list[str] = []

    headline = row.get("headline") or ""
    summary = row.get("summary") or ""
    title = row.get("current_title") or ""
    company = row.get("current_company") or ""
    industry = row.get("current_industry") or ""
    yoe = row.get("years_of_experience", 0)

    parts.append(f"{title} with {yoe} years of experience at {company} ({industry}).")
    if headline:
        parts.append(headline)
    if summary:
        parts.append(summary)

    for job in safe_list(row.get("career_history")):
        t = job.get("title", "")
        c = job.get("company", "")
        d = job.get("description", "")
        parts.append(f"{t} at {c}: {d}")

    skills = safe_list(row.get("skills"))
    if skills:
        skill_names = [s.get("name", "") for s in skills if s.get("name")]
        parts.append("Skills: " + ", ".join(skill_names) + ".")

    for edu in safe_list(row.get("education")):
        deg = edu.get("degree", "")
        field = edu.get("field_of_study", "")
        inst = edu.get("institution", "")
        parts.append(f"{deg} in {field} from {inst}.")

    return " ".join(p for p in parts if p)


def derive_career_facts(row: dict) -> dict:
    """
    Compute structured facts from career_history + skills used by
    features.py for trap-detection and experience scoring. All fields are
    deterministic and traceable back to raw profile data (no ML here).
    """
    history = safe_list(row.get("career_history"))
    skills = safe_list(row.get("skills"))
    yoe = float(row.get("years_of_experience", 0) or 0)

    total_months = sum(int(j.get("duration_months", 0) or 0) for j in history)
    n_employers = len({j.get("company") for j in history if j.get("company")})

    tenures = [int(j.get("duration_months", 0) or 0) for j in history if j.get("duration_months")]
    avg_tenure_months = sum(tenures) / len(tenures) if tenures else 0.0

    # Title-chaser: many employers, each held briefly.
    title_chaser = (
        n_employers >= 3
        and avg_tenure_months > 0
        and avg_tenure_months <= 18
    )

    # Consulting-only: every employer name matches the known consulting-firm
    # list (case-insensitive substring match).
    employer_names = {(j.get("company") or "").lower() for j in history}
    consulting_only = bool(employer_names) and all(
        any(firm in name for firm in CONSULTING_FIRMS) for name in employer_names
    )

    # Research-only: every role's industry/description reads as academic /
    # pure-research with no "production", "deployed", "users", "scale"
    # language anywhere in the career history.
    combined_desc = " ".join((j.get("description") or "") for j in history).lower()
    combined_industry = " ".join((j.get("industry") or "") for j in history).lower()
    research_signals = ("research lab" in combined_industry) or ("academic" in combined_industry)
    production_signals = any(
        kw in combined_desc for kw in ("production", "deployed", "real users", "scale", "shipped", "launched")
    )
    research_only = research_signals and not production_signals

    # Non-NLP specialization: CV/speech/robotics language dominates and no
    # NLP/IR/retrieval/search language appears anywhere.
    non_nlp_hits = any(term in combined_desc for term in NON_NLP_TERMS)
    nlp_hits = any(
        kw in combined_desc for kw in ("nlp", "retrieval", "search", "ranking", "embedding", "language model")
    )
    non_nlp_specialist = non_nlp_hits and not nlp_hits

    # Current-role tenure (recency of AI-specific experience matters for
    # the "recent wrapper-only AI experience" disqualifier check).
    current_job = next((j for j in history if j.get("is_current")), None)
    current_tenure_months = int(current_job.get("duration_months", 0) or 0) if current_job else 0

    # Skill quality: an "expert"/"advanced" skill claimed with near-zero
    # duration_months and zero endorsements is a hallmark of keyword
    # stuffing (or an honeypot). We compute a per-candidate ratio.
    n_skills = len(skills)
    suspicious_skill_claims = 0
    for s in skills:
        prof = (s.get("proficiency") or "").lower()
        dur = int(s.get("duration_months", 0) or 0)
        endorse = int(s.get("endorsements", 0) or 0)
        if prof in ("expert", "advanced") and dur <= 2 and endorse == 0:
            suspicious_skill_claims += 1
    suspicious_skill_ratio = (suspicious_skill_claims / n_skills) if n_skills else 0.0

    # Experience-consistency check: total career_history duration should be
    # roughly consistent with self-reported years_of_experience. Large
    # mismatches are a classic honeypot signature (schema logically
    # impossible, e.g., claimed YOE far exceeds sum of employer tenures, or
    # employer tenure implies a start date before the company plausibly
    # existed for a founding-team candidate).
    reported_months = yoe * 12
    experience_mismatch_months = abs(reported_months - total_months)
    experience_mismatch_ratio = (
        experience_mismatch_months / reported_months if reported_months > 0 else 0.0
    )

    # Assessment contradiction: claimed "expert"/"advanced" proficiency on
    # a skill where Redrob's own objective assessment score for that exact
    # skill is low (<30/100). skill_assessment_scores lives under
    # redrob_signals, not on the skill object itself, so this check spans
    # both structures.
    assessment_scores = safe_dict(row.get("redrob_signals")).get("skill_assessment_scores") or {}
    assessment_scores_lower = {(k or "").lower(): v for k, v in assessment_scores.items()}
    high_claims = [s for s in skills if (s.get("proficiency") or "").lower() in ("expert", "advanced")]
    contradicted = 0
    checked = 0
    for s in high_claims:
        name = (s.get("name") or "").lower()
        if name in assessment_scores_lower:
            checked += 1
            if float(assessment_scores_lower[name] or 0) < 30:
                contradicted += 1
    assessment_contradiction_ratio = (contradicted / checked) if checked else 0.0

    return {
        "total_career_months": total_months,
        "n_employers": n_employers,
        "avg_tenure_months": avg_tenure_months,
        "title_chaser": title_chaser,
        "consulting_only": consulting_only,
        "research_only": research_only,
        "non_nlp_specialist": non_nlp_specialist,
        "current_tenure_months": current_tenure_months,
        "n_skills": n_skills,
        "suspicious_skill_claims": suspicious_skill_claims,
        "suspicious_skill_ratio": suspicious_skill_ratio,
        "experience_mismatch_ratio": experience_mismatch_ratio,
        "assessment_contradiction_ratio": assessment_contradiction_ratio,
    }


def enrich_dataframe(df):
    """
    Apply build_candidate_text + derive_career_facts across the whole
    candidate DataFrame in one pass and attach results as new columns.
    """
    logger.info("Building candidate text and derived career facts for %d candidates", len(df))

    texts = []
    facts_rows = []
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        texts.append(build_candidate_text(row_dict))
        facts_rows.append(derive_career_facts(row_dict))

    df = df.copy()
    df["candidate_text"] = texts
    facts_df = __import__("pandas").DataFrame(facts_rows)
    for col in facts_df.columns:
        df[col] = facts_df[col].values
    return df
