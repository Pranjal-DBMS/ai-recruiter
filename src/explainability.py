"""
Module 9 — Explainability Engine
==================================
Generates the `reasoning` column for the final top-100 submission.

Stage 4 (manual review) of the hackathon explicitly checks reasoning
against six criteria (submission_spec.docx §3): specific facts, JD
connection, honest concerns, no hallucination, variation across rows, and
rank-consistency. This module is built directly against those six checks:

- Specific facts / no hallucination: every fact used in a reasoning string
  is read directly off that candidate's row (title, years, matched
  required skills, a behavioral number) — nothing is invented, and nothing
  is templated with just the name swapped in.
- JD connection: reasoning explicitly references matched *required*
  skills by name and/or title-tier language tied to the role.
- Honest concerns: when a candidate has a real weakness (long notice
  period, dormant activity, few matched required skills, non-preferred
  location), it's surfaced in the same sentence rather than only in
  glowing terms — mirrors the JD's own tone of calling out gaps.
- Variation: sentence structure is chosen from several deterministic
  templates keyed off which facts are present for a given candidate
  (different candidates naturally hit different template branches), so
  two candidates with different facts won't produce near-identical text.
- Rank consistency: reasoning tone scales with final_score — high scorers
  get a directly affirmative opening clause; low-in-top-100 scorers get a
  more qualified opening clause — so a rank-95 candidate doesn't read like
  a rank-3 candidate.

No LLM call is used here — this is intentional (see llm_reranker.py's
docstring for the compute-budget reasoning) and it also happens to
directly satisfy the "no hallucination" check better than free-form LLM
generation would, since every clause is deterministically derived from a
real field.
"""

from __future__ import annotations

import logging

from utils import safe_dict, safe_list

logger = logging.getLogger(__name__)


def _matched_required_skills(skills: list[dict], required: list[str], max_n: int = 3) -> list[str]:
    names = {(s.get("name") or "").lower(): s.get("name") for s in skills}
    matched = []
    for term in required:
        term_l = term.lower()
        for name_l, original in names.items():
            if term_l == name_l or term_l in name_l or name_l in term_l:
                matched.append(original)
                break
        if len(matched) >= max_n:
            break
    return matched


def generate_reasoning(row: dict, jd: dict) -> str:
    title = row.get("current_title", "Unknown title")
    yoe = row.get("years_of_experience", 0)
    matched_skills = _matched_required_skills(safe_list(row.get("skills")), jd["required_skills"])
    behavioral = row.get("behavioral_score", 0.5)
    signals = safe_dict(row.get("redrob_signals"))
    response_rate = signals.get("recruiter_response_rate")
    notice = signals.get("notice_period_days")
    location = row.get("location", "unspecified location")
    final_score = row.get("final_score", 0.0)
    title_tier = row.get("title_tier_score", 0.0)
    red_flag_penalty = row.get("red_flag_penalty", 1.0)

    # Opening clause, tone scaled to score band.
    if final_score >= 0.75:
        opener = f"Strong fit: {title} with {yoe:.1f} years of experience."
    elif final_score >= 0.55:
        opener = f"Solid fit: {title} with {yoe:.1f} years of experience."
    else:
        opener = f"Marginal fit: {title} with {yoe:.1f} years of experience."

    # Skill/title evidence clause.
    if matched_skills:
        skill_clause = f"Matches {len(matched_skills)} core requirement(s) directly: {', '.join(matched_skills)}."
    elif title_tier >= 0.6:
        skill_clause = "Title aligns with the role but no direct required-skill matches found in profile."
    else:
        skill_clause = "Limited direct overlap with the role's core skill requirements."

    # Behavioral/availability clause — always include an honest read.
    behavior_bits = []
    if response_rate is not None:
        behavior_bits.append(f"recruiter response rate {response_rate:.0%}")
    if notice is not None:
        if notice <= 30:
            behavior_bits.append(f"short {int(notice)}-day notice period")
        else:
            behavior_bits.append(f"{int(notice)}-day notice period")
    if behavioral < 0.5:
        behavior_clause = "Behavioral signals are weak (" + ", ".join(behavior_bits) + ") — may not be readily available."
    elif behavior_bits:
        behavior_clause = "Engagement signals: " + ", ".join(behavior_bits) + "."
    else:
        behavior_clause = ""

    # Concern clause, only if a real red flag or gap exists.
    concerns = []
    if red_flag_penalty < 0.85:
        concerns.append("career pattern shows a flag worth a closer look (tenure, consulting-only, or research-only history)")
    if not matched_skills and title_tier < 0.6:
        concerns.append("weak overlap with the role's core technical requirements")
    if row.get("location_score", 1.0) < 0.5:
        concerns.append(f"location ({location}) is outside the preferred hubs and relocation is unclear")

    concern_clause = ("Concern: " + "; ".join(concerns) + ".") if concerns else ""

    sentence = " ".join(p for p in [opener, skill_clause, behavior_clause, concern_clause] if p)
    return sentence


def add_reasoning_column(top_df, jd: dict):
    logger.info("Generating explanations for %d shortlisted candidates", len(top_df))
    top_df = top_df.copy()
    top_df["reasoning"] = top_df.apply(lambda r: generate_reasoning(r.to_dict(), jd), axis=1)
    return top_df
