"""
Module 6 — Feature Engineering
================================
Computes every per-candidate signal the ranker combines. Each feature is
in [0, 1] unless noted, so ranker.py can combine them with simple linear
weights.

Features
--------
1. semantic_score       — cosine similarity between candidate text
                           embedding and JD embedding (from FAISS/embedding
                           engine). Captures fuzzy relevance the structured
                           features below can't (novel phrasing, adjacent
                           domains).
2. skill_score           — TRUST-WEIGHTED match against required/preferred
                           skills. This is the module specifically designed
                           to defeat keyword stuffing:

                               skill_score = sum_i( match_i * trust_i * weight_i )
                                             / sum_i( weight_i )

                           where weight_i = 1.0 for required skills, 0.5 for
                           preferred skills, and trust_i in [0, 1] is a
                           function of (proficiency, duration_months,
                           endorsements) for that specific skill claim on
                           that candidate. A skill listed as "expert" with
                           0 months' use and 0 endorsements contributes
                           trust≈0.1, not 1.0 — this is exactly the
                           defense the JD asks for against candidates with
                           "all the AI keywords listed as skills" but no
                           real depth.
3. title_tier_score      — candidate's current_title mapped through the
                           JD's title-tier ladder (0..5, see jd_parser.py),
                           normalized to [0,1]. This is the single
                           strongest signal in this dataset: only 47 unique
                           titles exist, and 68% of the pool holds one of
                           12 titles with zero relevance to an AI
                           engineering role regardless of what's in their
                           skills list.
4. experience_score       — years_of_experience fit against the JD's 5-9
                           year band, softened per the JD's own language
                           ("we'll seriously consider candidates outside
                           the band if other signals are strong") — a
                           smooth trapezoid rather than a hard cutoff.
5. behavioral_score       — composite of redrob_signals: recency
                           (last_active_date), responsiveness
                           (recruiter_response_rate), availability
                           (open_to_work_flag, notice_period_days),
                           trustworthiness (verified_email/phone,
                           linkedin_connected), and technical credibility
                           (github_activity_score). This operationalizes
                           the JD's explicit instruction: "a perfect-on-
                           paper candidate who hasn't logged in for 6
                           months and has a 5% recruiter response rate is
                           ... not actually available. Down-weight them."
6. red_flag_penalty        — multiplicative penalty in (0, 1] from
                           candidate_builder.py's derived career facts:
                           title-chaser pattern, consulting-only career,
                           pure-research-only career, non-NLP
                           specialization, and skill-claim suspicion
                           ratio. Mirrors the JD's explicit "things we
                           explicitly do NOT want" section.
7. honeypot_score          — probability in [0,1] the profile is a
                           designed honeypot (logically-impossible
                           profile). Used as a hard filter, not just a
                           down-weight, matching the >10%-in-top-100
                           disqualification rule in the submission spec.

All formulas are deterministic and pure functions of the candidate row —
no LLM calls, so this stage costs microseconds per candidate and runs
comfortably inside the 5-minute ranking-step budget for all 100K rows.
"""

from __future__ import annotations

import logging
from datetime import date, datetime

import numpy as np
import pandas as pd

from utils import safe_dict, safe_list

logger = logging.getLogger(__name__)

PROFICIENCY_BASE_TRUST = {
    "beginner": 0.3,
    "intermediate": 0.55,
    "advanced": 0.8,
    "expert": 1.0,
}


# ---------------------------------------------------------------------------
# 1. Semantic score — thin wrapper, actual embedding work happens upstream
# ---------------------------------------------------------------------------

def semantic_scores_from_similarity(raw_cosine: np.ndarray) -> np.ndarray:
    """Cosine similarity is already in [-1, 1] (usually [0, 1] for this
    domain); rescale to [0, 1] defensively."""
    return np.clip((raw_cosine + 1.0) / 2.0, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 2. Skill score (trust-weighted)
# ---------------------------------------------------------------------------

def _skill_trust(skill: dict, assessment_scores: dict) -> float:
    prof = (skill.get("proficiency") or "intermediate").lower()
    base = PROFICIENCY_BASE_TRUST.get(prof, 0.5)
    duration = int(skill.get("duration_months", 0) or 0)
    endorsements = int(skill.get("endorsements", 0) or 0)
    name = (skill.get("name") or "")

    # Duration credibility: full credit at 12+ months of use, tapering to
    # a floor of 0.15 for a claimed skill with 0 months of use.
    duration_factor = min(1.0, 0.15 + 0.85 * min(duration, 12) / 12.0)

    # Endorsement credibility: modest boost, capped, so it can't alone
    # rescue a 0-duration claim.
    endorsement_factor = min(1.0, 0.7 + 0.3 * min(endorsements, 5) / 5.0)

    self_reported_trust = base * duration_factor * endorsement_factor

    # skill_assessment_scores (redrob_signals) is an OBJECTIVE, Redrob-
    # administered per-skill test score (0-100) — not something the
    # candidate self-reports, so it's the highest-confidence signal we
    # have when present. A candidate claiming "expert" proficiency who
    # scored 15/100 on Redrob's own assessment for that exact skill is
    # close to the textbook keyword-stuffing / honeypot signature the JD
    # warns about; a claimed "intermediate" who scored 92/100 is
    # under-claiming, not over-claiming, and should get full credit.
    #
    # Not every skill has a matching assessment (candidates only take
    # assessments for some skills), so we blend: when an assessment
    # exists for this exact skill name, it dominates the trust score
    # (80% weight) with the self-reported factors as a minor adjustment;
    # when absent, we fall back to self-reported factors alone.
    assessed = None
    for assess_name, assess_score in (assessment_scores or {}).items():
        if (assess_name or "").lower() == name.lower():
            assessed = float(assess_score) / 100.0
            break

    if assessed is not None:
        trust = 0.8 * assessed + 0.2 * self_reported_trust
    else:
        trust = self_reported_trust

    return float(np.clip(trust, 0.05, 1.0))


def compute_skill_score(
    skills: list[dict], required: list[str], preferred: list[str], assessment_scores: dict | None = None
) -> float:
    skills = safe_list(skills)
    if not skills:
        return 0.0

    assessment_scores = assessment_scores or {}
    skill_map: dict[str, dict] = {}
    for s in skills:
        name = (s.get("name") or "").lower()
        if name:
            skill_map[name] = s

    def _match_weight(term_list: list[str], weight: float) -> tuple[float, float]:
        total_weight = 0.0
        earned = 0.0
        for term in term_list:
            total_weight += weight
            term_l = term.lower()
            # substring match against candidate skill names (handles
            # "vector database" matching "Pinecone"/"FAISS" entries loosely
            # only when the literal term appears; exact-name match is the
            # primary path).
            hit_skill = None
            for name, skill_obj in skill_map.items():
                if term_l == name or term_l in name or name in term_l:
                    hit_skill = skill_obj
                    break
            if hit_skill is not None:
                earned += weight * _skill_trust(hit_skill, assessment_scores)
        return earned, total_weight

    earned_req, weight_req = _match_weight(required, weight=1.0)
    earned_pref, weight_pref = _match_weight(preferred, weight=0.5)

    total_weight = weight_req + weight_pref
    if total_weight == 0:
        return 0.0
    return float(np.clip((earned_req + earned_pref) / total_weight, 0.0, 1.0))


# ---------------------------------------------------------------------------
# 3. Title tier score
# ---------------------------------------------------------------------------

def build_title_tier_lookup(title_tiers: dict[int, list[str]]) -> dict[str, int]:
    lookup = {}
    for tier, titles in title_tiers.items():
        for t in titles:
            lookup[t.lower()] = tier
    return lookup


def compute_title_tier_score(current_title: str, tier_lookup: dict[str, int], max_tier: int = 5) -> float:
    tier = tier_lookup.get((current_title or "").lower())
    if tier is None:
        return 0.3  # unknown title: neutral-low, neither trap nor trusted
    return float(tier / max_tier)


# ---------------------------------------------------------------------------
# 4. Experience score — smooth trapezoid around the JD's 5-9 year band
# ---------------------------------------------------------------------------

def compute_experience_score(yoe: float, min_exp: float, max_exp: float, soft_margin: float = 3.0) -> float:
    if yoe < 0:
        return 0.0
    if min_exp <= yoe <= max_exp:
        return 1.0
    if yoe < min_exp:
        # Ramp up from 0 at (min_exp - soft_margin) to 1.0 at min_exp.
        floor = max(0.0, min_exp - soft_margin)
        if yoe <= floor:
            return 0.0
        return float((yoe - floor) / (min_exp - floor))
    # yoe > max_exp: ramp down from 1.0 at max_exp to 0.4 floor at
    # (max_exp + soft_margin*2), since very senior candidates the JD says
    # to "seriously consider" rather than punish hard.
    ceiling = max_exp + soft_margin * 2
    if yoe >= ceiling:
        return 0.4
    span = ceiling - max_exp
    return float(1.0 - 0.6 * (yoe - max_exp) / span)


# ---------------------------------------------------------------------------
# 5. Behavioral score
# ---------------------------------------------------------------------------

def _days_since(date_str: str, reference: date) -> float:
    try:
        d = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
        return max(0, (reference - d).days)
    except (ValueError, TypeError):
        return 9999.0


def compute_behavioral_score(signals: dict, reference_date: date | None = None) -> float:
    if not signals:
        return 0.3

    reference_date = reference_date or date.today()

    # Recency: full credit if active in last 14 days, decaying to 0 by 180 days.
    days_inactive = _days_since(signals.get("last_active_date", ""), reference_date)
    recency = float(np.clip(1.0 - (days_inactive - 14) / (180 - 14), 0.0, 1.0)) if days_inactive > 14 else 1.0

    open_to_work = 1.0 if signals.get("open_to_work_flag") else 0.4

    response_rate = float(signals.get("recruiter_response_rate", 0.0) or 0.0)

    notice = float(signals.get("notice_period_days", 60) or 60)
    notice_score = float(np.clip(1.0 - (notice - 30) / (180 - 30), 0.0, 1.0)) if notice > 30 else 1.0

    verified_bits = [
        bool(signals.get("verified_email")),
        bool(signals.get("verified_phone")),
        bool(signals.get("linkedin_connected")),
    ]
    trust = sum(verified_bits) / 3.0

    github = float(signals.get("github_activity_score", -1) or -1)
    github_score = 0.5 if github < 0 else float(np.clip(github / 100.0, 0.0, 1.0))

    interview_completion = float(signals.get("interview_completion_rate", 0.7) or 0.7)

    # Profile completeness (0-100): a thin, low-weight signal — an
    # incomplete profile isn't disqualifying, but a fully-filled-out one
    # is weak evidence the candidate is actually engaged with the platform.
    completeness = float(signals.get("profile_completeness_score", 60) or 60) / 100.0

    # Market interest: recruiters actively bookmarking/finding this
    # candidate recently is an independent "this person is a credible,
    # in-demand profile" signal, distinct from whether THEY respond.
    saved = float(signals.get("saved_by_recruiters_30d", 0) or 0)
    searched = float(signals.get("search_appearance_30d", 0) or 0)
    market_interest = float(np.clip(0.6 * min(saved, 10) / 10.0 + 0.4 * min(searched, 20) / 20.0, 0.0, 1.0))

    # offer_acceptance_rate is -1 when the candidate has no prior offer
    # history (common, especially for less-active candidates) — treat
    # that as neutral rather than penalizing candidates who simply
    # haven't been made an offer yet. When present, a low acceptance
    # rate is a mild real-world signal (may accept-then-ghost, or price
    # expectations don't match offers received).
    offer_acceptance = float(signals.get("offer_acceptance_rate", -1) or -1)
    offer_acceptance_score = 0.6 if offer_acceptance < 0 else float(np.clip(offer_acceptance, 0.0, 1.0))

    # Weighted composite. Recency and response_rate weighted highest,
    # matching the JD's explicit instruction to down-weight dormant /
    # unresponsive "perfect-on-paper" candidates. All 23 redrob_signals
    # fields are represented here either directly or via the derived
    # market_interest/trust composites (skill_assessment_scores feeds
    # skill_score instead, in compute_skill_score/_skill_trust, since
    # it's a per-skill rather than per-candidate signal; salary/work-mode
    # fields are used for match filtering in ranker.py, not here).
    score = (
        0.25 * recency
        + 0.18 * response_rate
        + 0.12 * open_to_work
        + 0.08 * notice_score
        + 0.08 * trust
        + 0.07 * github_score
        + 0.05 * interview_completion
        + 0.05 * completeness
        + 0.07 * market_interest
        + 0.05 * offer_acceptance_score
    )
    return float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------------------------
# 6. Red-flag penalty (multiplicative, from candidate_builder facts)
# ---------------------------------------------------------------------------

def compute_red_flag_penalty(facts: dict) -> float:
    penalty = 1.0
    if facts.get("title_chaser"):
        penalty *= 0.75
    if facts.get("consulting_only"):
        penalty *= 0.7
    if facts.get("research_only"):
        penalty *= 0.6
    if facts.get("non_nlp_specialist"):
        penalty *= 0.65
    # Suspicious skill claims scale the penalty continuously rather than a
    # step function, since a single stuffed skill among 20 real ones
    # shouldn't tank an otherwise-strong profile.
    ratio = float(facts.get("suspicious_skill_ratio", 0.0) or 0.0)
    penalty *= float(np.clip(1.0 - 0.6 * ratio, 0.3, 1.0))
    return float(np.clip(penalty, 0.05, 1.0))


# ---------------------------------------------------------------------------
# 7. Honeypot detection
# ---------------------------------------------------------------------------

def compute_honeypot_score(row: dict, facts: dict) -> float:
    """
    Returns a probability-like score in [0,1] that this profile is a
    designed honeypot: a logically-impossible profile inserted as a trap
    (per submission_spec.docx §7, e.g. "8 years experience at a company
    founded 3 years ago", "expert proficiency with 0 years used").

    We don't have ground-truth company founding dates, so we detect the
    *general pattern* the spec describes: internal inconsistency between
    claimed seniority/proficiency and the underlying evidence for it.
    """
    score = 0.0

    # (a) Reported years_of_experience wildly inconsistent with the sum of
    # career_history durations (>60% mismatch).
    if facts.get("experience_mismatch_ratio", 0.0) > 0.6:
        score += 0.35

    # (b) Many "expert"-proficiency skills claimed with ~0 months of use
    # and 0 endorsements — the textbook honeypot skill pattern.
    if facts.get("suspicious_skill_ratio", 0.0) >= 0.4 and facts.get("n_skills", 0) >= 5:
        score += 0.35

    # (c) years_of_experience is implausibly low for the seniority implied
    # by current_title (e.g., "Senior"/"Lead"/"Staff" title with < 2 years
    # total experience).
    title = (row.get("current_title") or "").lower()
    yoe = float(row.get("years_of_experience", 0) or 0)
    if any(t in title for t in ("senior", "staff", "lead")) and yoe < 2:
        score += 0.3

    # (d) current-role tenure exceeds total reported years of experience
    # (a role can't be longer than the candidate's whole career).
    current_tenure_years = facts.get("current_tenure_months", 0) / 12.0
    if current_tenure_years > yoe + 0.5:
        score += 0.3

    # (e) A claimed "expert" skill contradicted by Redrob's own objective
    # assessment score for that exact skill (e.g. "expert" proficiency,
    # assessment score 12/100). This is the highest-confidence honeypot
    # signal available, since skill_assessment_scores is Redrob-
    # administered rather than self-reported — it's very hard to fake this
    # pattern by accident.
    if facts.get("assessment_contradiction_ratio", 0.0) >= 0.3:
        score += 0.4

    return float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Orchestration: apply all of the above across a DataFrame
# ---------------------------------------------------------------------------

def compute_all_features(df: pd.DataFrame, jd: dict, semantic_similarity: np.ndarray) -> pd.DataFrame:
    """
    df must already have `candidate_text` and the derived-facts columns
    from candidate_builder.enrich_dataframe(). semantic_similarity is a
    1D array aligned to df's row order (cosine sim to JD embedding).
    """
    logger.info("Computing features for %d candidates", len(df))
    df = df.copy()

    df["semantic_score"] = semantic_scores_from_similarity(np.asarray(semantic_similarity))

    df["skill_score"] = df.apply(
        lambda r: compute_skill_score(
            r["skills"], jd["required_skills"], jd["preferred_skills"],
            assessment_scores=safe_dict(r["redrob_signals"]).get("skill_assessment_scores"),
        ),
        axis=1,
    )

    tier_lookup = build_title_tier_lookup(jd["title_tiers"])
    df["title_tier_score"] = df["current_title"].apply(lambda t: compute_title_tier_score(t, tier_lookup))

    df["experience_score"] = df["years_of_experience"].apply(
        lambda y: compute_experience_score(y, jd["min_experience"], jd["max_experience"])
    )

    df["behavioral_score"] = df["redrob_signals"].apply(compute_behavioral_score)

    fact_cols = [
        "title_chaser", "consulting_only", "research_only", "non_nlp_specialist",
        "suspicious_skill_ratio", "n_skills", "experience_mismatch_ratio", "current_tenure_months",
        "assessment_contradiction_ratio",
    ]
    df["red_flag_penalty"] = df.apply(
        lambda r: compute_red_flag_penalty({c: r[c] for c in fact_cols if c in r}), axis=1
    )

    df["honeypot_score"] = df.apply(
        lambda r: compute_honeypot_score(
            {"current_title": r["current_title"], "years_of_experience": r["years_of_experience"]},
            {c: r[c] for c in fact_cols if c in r},
        ),
        axis=1,
    )

    return df
