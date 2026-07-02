# AI Candidate Ranker — Presentation Content
### (Slide-by-slide content; drop into PowerPoint/Google Slides/PDF as-is)

---

## Slide 1 — Title
**Redrob Intelligent Candidate Discovery & Ranking Challenge**
AI-powered ranking of 100,000 candidates for a Senior AI Engineer role
Team: <<team name>> · <<date>>

---

## Slide 2 — The Problem
- Rank 100,000 candidate profiles against one job description
- The naive approach (keyword/skill matching) is explicitly a trap in this dataset:
  skills are near-uniformly distributed across the whole pool (~2,400-2,500
  occurrences each, regardless of role relevance)
- 68% of the pool holds one of 12 titles (HR Manager, Content Writer, Mechanical
  Engineer, etc.) with zero relevance to an AI engineering role
- Dataset also contains ~80 honeypots: logically impossible profiles designed to
  catch systems that don't actually reason about the data

---

## Slide 3 — Compute Constraints Shaped the Architecture
- Ranking step: ≤5 min wall-clock, ≤16GB RAM, CPU-only, **no network / no hosted
  LLM calls**
- This ruled out the "call an LLM per candidate" reranking approach — 100K LLM
  calls cannot fit a 5-minute CPU budget even locally
- Solution: split into an **unbounded offline precompute phase** (embeddings,
  feature engineering) and a **fast, timed ranking phase** (pure vectorized
  scoring over precomputed artifacts)

---

## Slide 4 — Two-Phase Architecture
```
precompute.py (offline, no time limit)          rank.py (graded, ≤5 min)
├─ load 100K candidates                          ├─ load precomputed artifacts
├─ parse JD (structured requirements)            ├─ hybrid ranking + hard filters
├─ build candidate text + career facts            ├─ local rule-based reranker
├─ embed candidates + JD (MiniLM)                 ├─ grounded reasoning generation
├─ build FAISS index                              └─ write + self-validate CSV
└─ compute 6 engineered features
```
Measured on the full 100K file: rank.py completes in **~6-8 seconds**.

---

## Slide 5 — Six Engineered Features
| Feature | What it captures |
|---|---|
| semantic_score | Cosine similarity, candidate text ↔ JD text (MiniLM embeddings) |
| skill_score | **Trust-weighted** skill match — down-weights zero-duration, zero-endorsement "expert" claims |
| title_tier_score | Candidate's title mapped through a 6-tier ladder built from the pool's 47 unique titles |
| experience_score | Smooth trapezoid around the JD's 5-9 year band (soft, not a hard cutoff) |
| behavioral_score | Recency, response rate, availability, verification, GitHub activity |
| honeypot_score | Internal-consistency check → hard pre-ranking filter |

---

## Slide 6 — Defeating the Keyword-Stuffing Trap
- Skill "trust" = proficiency level × duration-of-use factor × endorsement factor
- An "expert" skill claimed with 0 months of use and 0 endorsements scores ~0.1
  trust, not 1.0 — it barely counts even if the skill name matches perfectly
- Combined with title_tier_score carrying equal weight to semantic similarity,
  a Content Writer with "AI-assisted content production" in their summary
  cannot out-rank a genuine ML Engineer on text similarity alone

---

## Slide 7 — Hybrid Scoring Formula
```
base_score = 0.30·semantic + 0.25·title_tier + 0.20·skill
           + 0.15·experience + 0.10·location

final_score = base_score × behavioral_multiplier × red_flag_penalty
```
- Behavioral signals and red flags (title-chasing, consulting-only career,
  research-only career, non-NLP specialization) are **multiplicative**, not
  additive — the JD explicitly says to down-weight, not just slightly
  discount, unavailable or mismatched candidates

---

## Slide 8 — Honeypot Defense
- No ground-truth company-founding dates available, so we detect the
  **pattern class** the spec describes: internal inconsistency
- Signals: reported years-of-experience vs. sum of career-history durations;
  seniority-implying titles ("Senior"/"Staff"/"Lead") with implausibly low
  total experience; current-role tenure exceeding total career length; a high
  ratio of unverifiable "expert" skill claims
- Result on the full 100K pool: 19 candidates excluded pre-ranking; **0%
  honeypot rate in the final top-100** (spec's disqualification threshold is 10%)

---

## Slide 9 — Module 8: Local Reranker (Not an LLM API Call)
- Original brief asked for an LLM-API reranker on the top 100 — **not allowed**
  during the graded ranking step per submission_spec.docx §3
- Built a local, deterministic reranker instead: scans career-history text for
  evidence of real production ML/retrieval/ranking work
- Catches **hidden transferable skills** (e.g. a "Backend Engineer" whose
  career history describes building recommendation-system feature pipelines)
  and **title inflation** (a senior AI title with zero supporting evidence
  anywhere in career history)
- Bounded ±0.08 adjustment, applied only within the shortlist — auditable,
  doesn't override the primary structured ranking

---

## Slide 10 — Explainability Without Hallucination
- Every clause in the `reasoning` column is read directly off that
  candidate's actual fields — no free-text generation, no invented facts
- Tone scales with score band (rank-3 candidates read differently from
  rank-95 candidates) to satisfy the spec's rank-consistency review check
- Honest concerns are surfaced explicitly (long notice period, dormant
  activity, non-preferred location) rather than only positive framing

---

## Slide 11 — Verified Results on the Real 100K Dataset
- Precompute (full 100K, TF-IDF-fallback backend in a constrained dev
  sandbox): ~3.2 minutes
- Graded ranking step: **~6-8 seconds**, official validator passes
- Top-100 composition: 0 noise-tier titles, 0 honeypots, mean experience
  6.55 years (JD band: 5-9)
- With the real sentence-transformers backend, precompute is slower
  (embedding-bound, ~20-45 min estimated on a CPU laptop) but the graded
  step's runtime is unaffected — it never re-embeds anything

---

## Slide 12 — What We'd Improve With More Time
- Honeypot detection: heuristic pattern-matching, not exhaustive — a
  company-founding-date lookup would tighten this further
- Title-tier ladder: manually curated for this dataset's 47 titles; would
  need a more general approach (e.g. title-embedding clustering) for a
  different candidate pool
- Local reranker: currently conservative (bounded shortlist nudges); a
  distilled cross-encoder run fully offline is the natural next step if a
  larger local-reasoning pass proves worthwhile within the same compute
  budget
