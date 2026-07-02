"""
Module 2 — Job Description Parser
==================================
Parses job_description.docx into a structured requirements object.

Design decision (read before assuming this is "just regex")
--------------------------------------------------------------
This particular JD is unusual: it's long-form prose, written explicitly to
punish naive keyword extraction ("The right answer to this JD is not 'find
candidates whose skills section contains the most AI keywords'"). A JD
parser that just regexes out a "Requirements:" bullet list would miss most
of the signal — the disqualifiers, the "things we explicitly do NOT want"
section, and the "how to read between the lines" ideal-candidate paragraph
are all prose, not bullets.

So this module does two things:

1. `extract_sections()` — generic, reusable text extraction from the docx
   (headings, bullet-like lines, tables) via python-docx + regex. This is
   the part that would generalize to a different JD next quarter.
2. `REQUIREMENTS` — a small, explicit, human-reviewed structured object
   encoding the qualitative rules that a regex genuinely cannot recover
   reliably (disqualifier patterns, the "do NOT want" list, the tier
   description). This is intentionally maintained as reviewable data, not
   buried in ranker.py, so it's auditable and swappable per role.

This mirrors how you'd actually do this in production: cheap NLP for the
easy 80% (skills list, experience range), and a lightweight
human-in-the-loop config for the qualitative 20% that determines whether
you catch the traps the JD warns you about.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

import docx

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Part 1: generic docx text extraction
# ---------------------------------------------------------------------------

def read_docx_text(path: str | Path) -> str:
    """Extract all paragraph + table text from a .docx file as plain text."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JD file not found: {path}")

    document = docx.Document(str(path))
    lines = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            lines.append(" | ".join(c.text for c in row.cells))
    return "\n".join(lines)


def extract_min_experience(text: str) -> Optional[float]:
    """Pull a 'X-Y years' style range out of the JD text; returns the low end."""
    m = re.search(r"(\d+)\s*[-–]\s*(\d+)\s*years", text)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+)\+?\s*years", text)
    if m:
        return float(m.group(1))
    return None


def extract_bulleted_skills(text: str) -> list[str]:
    """
    Heuristic skill-phrase extraction: pull capitalized tech tokens and
    known ML/AI/infra terms mentioned near skill-describing sentences.
    This feeds `required_skills`/`preferred_skills` as a *starting point*;
    REQUIREMENTS below is the reviewed, final list actually used by the
    ranker.
    """
    known_terms = [
        "sentence-transformers", "OpenAI embeddings", "BGE", "E5", "Pinecone",
        "Weaviate", "Qdrant", "Milvus", "OpenSearch", "Elasticsearch", "FAISS",
        "Python", "NDCG", "MRR", "MAP", "A/B test", "LoRA", "QLoRA", "PEFT",
        "XGBoost", "learning-to-rank", "RAG", "LLM", "NLP", "IR",
        "embeddings", "retrieval", "ranking", "fine-tuning", "hybrid search",
        "vector database", "BM25",
    ]
    found = [t for t in known_terms if t.lower() in text.lower()]
    return found


# ---------------------------------------------------------------------------
# Part 2: curated structured requirements (the part that carries the real
# signal for this specific, deliberately-adversarial JD)
# ---------------------------------------------------------------------------

REQUIREMENTS = {
    "role": "Senior AI Engineer — Founding Team",
    "company": "Redrob AI",
    "locations_preferred": ["Pune", "Noida"],
    "locations_acceptable": ["Hyderabad", "Mumbai", "Delhi NCR", "Delhi", "Gurgaon", "Gurugram", "Bengaluru", "Bangalore"],
    "country_required": "India",
    "min_experience": 5,
    "max_experience": 9,
    "experience_soft_band": True,  # JD explicitly says the range is soft if other signals are strong

    # Things you absolutely need (hard, high-weight skill signals)
    "required_skills": [
        "embeddings", "sentence-transformers", "retrieval", "vector database",
        "FAISS", "Pinecone", "Weaviate", "Qdrant", "Milvus", "OpenSearch",
        "Elasticsearch", "hybrid search", "Python", "NDCG", "MRR", "MAP",
        "A/B testing", "ranking", "evaluation framework",
    ],
    # Nice-to-have, lower weight
    "preferred_skills": [
        "LoRA", "QLoRA", "PEFT", "fine-tuning", "learning-to-rank", "XGBoost",
        "HR tech", "recruiting tech", "marketplace", "distributed systems",
        "large-scale inference", "open source",
    ],
    "soft_skills": [
        "writing", "async communication", "ownership", "mentoring",
        "product thinking", "shipping under ambiguity",
    ],
    "seniority": "senior / founding engineer (IC, hands-on)",

    # Titles that map to genuine relevance for this role, ordered low -> high
    # tier. Mirrors the observed title distribution in the candidate pool
    # (only 47 unique titles; see notebooks/eda for the full histogram).
    "title_tiers": {
        # tier 0: no relevance to an AI/ML engineering role at all
        0: [
            "Business Analyst", "HR Manager", "Mechanical Engineer", "Accountant",
            "Project Manager", "Customer Support", "Operations Manager",
            "Content Writer", "Sales Executive", "Civil Engineer",
            "Graphic Designer", "Marketing Manager",
        ],
        # tier 1: general software engineering, not ML-specific
        1: [
            "Software Engineer", "Full Stack Developer", "Cloud Engineer",
            "Java Developer", ".NET Developer", "DevOps Engineer",
            "Mobile Developer", "Frontend Engineer", "QA Engineer",
        ],
        # tier 2: data-adjacent engineering — closer, still not ML/ranking core
        2: [
            "Analytics Engineer", "Data Engineer", "Data Analyst",
            "Backend Engineer", "Senior Data Engineer", "Senior Software Engineer",
        ],
        # tier 3: entry-level or narrow ML titles
        3: [
            "Junior ML Engineer", "Data Scientist", "AI Research Engineer",
            "Computer Vision Engineer",
        ],
        # tier 4: core, matching ML/AI engineering titles
        4: [
            "ML Engineer", "AI Specialist", "Senior Software Engineer (ML)",
            "Recommendation Systems Engineer", "Machine Learning Engineer",
            "Applied ML Engineer", "Search Engineer", "AI Engineer",
            "Senior Data Scientist",
        ],
        # tier 5: exactly the role's domain — retrieval/ranking/NLP seniority
        5: [
            "NLP Engineer", "Senior NLP Engineer", "Senior Machine Learning Engineer",
            "Staff Machine Learning Engineer", "Senior AI Engineer", "Lead AI Engineer",
            "Senior Applied Scientist",
        ],
    },

    # From "Things we explicitly do NOT want" — encoded as detectable rules,
    # applied in features.py as penalties rather than hard excludes (the JD
    # says "consider outside the band if other signals are strong", so we
    # avoid brittle hard cuts except for the honeypot / disqualifier cases).
    "disqualifiers_hard": {
        # Career spent entirely in pure-research environments, no
        # production deployment signal in any role description.
        "pure_research_only": True,
        # AI experience under 12 months AND consists only of
        # LangChain/OpenAI-wrapper-style work with no pre-LLM production ML.
        "recent_wrapper_only_ai_experience": True,
    },
    "disqualifiers_soft_penalty": {
        # Consulting-only career (TCS, Infosys, Wipro, Accenture, Cognizant,
        # Capgemini) for the *entire* career history.
        "consulting_only_firms": [
            "TCS", "Tata Consultancy Services", "Infosys", "Wipro", "Accenture",
            "Cognizant", "Capgemini",
        ],
        # Title-chaser pattern: senior-title jumps roughly every <=1.5 years
        # (18 months) across 3+ employers.
        "title_chaser_avg_tenure_months_threshold": 18,
        "title_chaser_min_employers": 3,
        # Vision/speech/robotics-only without NLP/IR exposure.
        "non_nlp_specialization_terms": ["computer vision", "speech recognition", "robotics"],
        # Senior IC who has been in pure "architecture"/"tech lead" titles
        # (not hands-on) for 18+ months.
        "non_coding_leadership_months_threshold": 18,
    },

    # Company-size / stage signal: JD is a Series A "founding team" role;
    # candidates whose entire career is at 10001+ orgs (large-co only) are
    # not disqualified but get no bonus; candidates with startup/mid-size
    # exposure get a small positive nudge, matching "scrappy" ask.
    "prefers_startup_exposure": True,

    "notice_period_preference_days": 30,
    "notice_period_hard_cap_days": None,  # JD: "still in scope but the bar gets higher" — soft only
}


def parse_job_description(docx_path: str | Path) -> dict:
    """
    Parse job_description.docx and return a structured requirements dict.

    Returns REQUIREMENTS (the curated, reviewed structure above) enriched
    with a few fields recovered directly from the document text, so the
    output is traceable back to the source file rather than being pure
    hard-coded config.
    """
    text = read_docx_text(docx_path)

    parsed = dict(REQUIREMENTS)  # shallow copy
    parsed["raw_text"] = text
    parsed["extracted_min_experience_from_text"] = extract_min_experience(text)
    parsed["extracted_skill_mentions"] = extract_bulleted_skills(text)

    # Sanity-check the curated config against the source doc rather than
    # trusting it blindly.
    extracted_min = parsed["extracted_min_experience_from_text"]
    if extracted_min is not None and extracted_min != parsed["min_experience"]:
        logger.warning(
            "Curated min_experience=%s does not match text-extracted value=%s; "
            "verify REQUIREMENTS in jd_parser.py is still in sync with job_description.docx",
            parsed["min_experience"], extracted_min,
        )

    logger.info(
        "Parsed JD: role=%s, min_exp=%s-%s, %d required skills, %d preferred skills",
        parsed["role"], parsed["min_experience"], parsed["max_experience"],
        len(parsed["required_skills"]), len(parsed["preferred_skills"]),
    )
    return parsed


def build_jd_search_text(parsed_jd: dict) -> str:
    """
    Build the text string that gets embedded for semantic similarity
    against candidate text. We deliberately compose this from the ideal-
    candidate description rather than embedding the entire 1500-word JD
    verbatim (which would dilute the embedding with disclaimers, culture
    notes, and hackathon meta-commentary that isn't candidate-relevant).
    """
    parts = [
        f"{parsed_jd['role']} at an AI-native product company.",
        "Seeking a senior AI/ML engineer with production experience in "
        "embeddings-based retrieval, vector search, and ranking systems "
        "deployed to real users at scale.",
        "Required: " + ", ".join(parsed_jd["required_skills"]) + ".",
        "Preferred: " + ", ".join(parsed_jd["preferred_skills"]) + ".",
        "Ideal candidate has shipped an end-to-end ranking, search, or "
        "recommendation system at a product company (not pure research, "
        "not consulting-services-only), has strong opinions on hybrid "
        "retrieval and offline/online evaluation, and is comfortable "
        "moving fast in an early-stage startup environment.",
    ]
    return " ".join(parts)


if __name__ == "__main__":
    import argparse
    import json as _json

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ap = argparse.ArgumentParser(description="Parse job_description.docx")
    ap.add_argument("--jd", required=True)
    args = ap.parse_args()

    parsed = parse_job_description(args.jd)
    printable = {k: v for k, v in parsed.items() if k != "raw_text"}
    print(_json.dumps(printable, indent=2))
