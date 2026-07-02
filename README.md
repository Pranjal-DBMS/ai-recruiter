# ai-recruiter — Redrob Hackathon Candidate Ranker

An end-to-end system that ranks the 100,000-candidate Redrob pool against
the "Senior AI Engineer — Founding Team" job description and produces a
top-100 `submission.csv` per `submission_spec.docx`.

## Read this first: how this repo satisfies the compute constraints

The submission spec (`submission_spec.docx` §3) requires the **ranking
step** to complete in **≤5 minutes, ≤16GB RAM, CPU-only, with no network
access**, and forbids calling hosted LLM APIs during ranking. It also
explicitly allows an **unbounded offline pre-computation step** as long as
it's documented (§10.3).

This repo is split accordingly into two phases:

| Phase | Script | Time budget | What it does |
|---|---|---|---|
| Offline | `precompute.py` | unbounded (run once) | Loads all 100K candidates, embeds them + the JD with a local sentence-transformer, builds a FAISS index, computes every engineered feature. Saves everything to `data/` and `models/`. |
| Graded | `rank.py` | **≤5 min, CPU, no network** | Loads the precomputed artifacts, applies the hybrid ranker + local reranker + explainability engine, writes `submission.csv`, self-validates it. |

On the actual 100,000-candidate file, `rank.py` completes in **under 10
seconds** end-to-end (measured on this repo's test environment — see
"Verified results" below) — comfortably inside the 5-minute budget even
accounting for a slower judge machine.

## Architecture

```
candidates.jsonl (100K) ──┐
                           ├─► precompute.py (offline, no time limit)
job_description.docx ─────┘         │
                                     ├─ data_loader.py       (Module 1: stream-load JSONL)
                                     ├─ jd_parser.py         (Module 2: structured JD requirements)
                                     ├─ candidate_builder.py (Module 3: candidate text + career facts)
                                     ├─ embedding_engine.py  (Module 4: sentence-transformer embeddings)
                                     ├─ vector_search.py     (Module 5: FAISS index)
                                     └─ features.py          (Module 6: semantic/skill/title/exp/behavioral/honeypot scores)
                                     ▼
                     data/candidates_enriched.parquet
                     models/*.npy, faiss_index.bin, jd_parsed.json
                                     │
                                     ├─► rank.py (graded, ≤5 min, CPU-only, no network)
                                          ├─ ranker.py          (Module 7: hybrid weighted scoring + honeypot hard filter)
                                          ├─ llm_reranker.py    (Module 8: LOCAL rule-based reranker — see note below)
                                          ├─ explainability.py  (Module 9: grounded, varied reasoning text)
                                          └─ submission.py      (Module 10: top-100 CSV + self-validation)
                                     ▼
                              outputs/submission.csv
```

### Module 8 naming note

The original project brief asked for an LLM-API reranker over the top
100. `submission_spec.docx` explicitly forbids hosted LLM calls during the
ranking step (no network) and the 5-minute budget wouldn't fit 100K LLM
calls even with a local model. `llm_reranker.py` therefore implements a
**local, deterministic, rule-based reranker** that does what an LLM
reranker is actually for — catching hidden transferable skills and title
inflation via career-history text-pattern evidence — without violating the
compute/network constraints. See the module's docstring for the full
reasoning.

### Why title matters more than the brief's example weights suggest

EDA on the real 100K-candidate file shows only **47 unique
`current_title` values**, with a clean tier structure: 12 generic titles
(HR Manager, Content Writer, Mechanical Engineer, etc.) account for **68%
of the pool** and have zero relevance to this role regardless of what
skills are listed on the profile — skills themselves are near-uniformly
distributed across the whole pool (~2,400-2,500 occurrences each out of
20,000 sampled, irrespective of role), so skill-keyword matching alone is
close to useless as a discriminator. This matches the JD's own explicit
warning against ranking by AI-keyword count. `ranker.py`'s weighting
(`title_tier_score` at 0.25, on par with `semantic_score` at 0.30) and the
multiplicative `red_flag_penalty`/`behavioral_multiplier` design are built
directly against this.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# PyTorch CPU build (smaller download, no CUDA needed):
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

First run of `precompute.py` needs network access once, to download the
`all-MiniLM-L6-v2` model (~90MB) into `models/sentence_transformer_cache/`.
Once cached, `rank.py` never touches the network.

## Run

```bash
# 1. Offline precompute (run once; ~15-45 min on a CPU laptop for the real
#    sentence-transformer backend; re-run only if candidates.jsonl or
#    job_description.docx change)
python precompute.py --candidates data/candidates.jsonl --jd data/job_description.docx

# 2. Graded ranking step (the single command Stage 3 reproduces)
python rank.py --candidates data/candidates.jsonl --out outputs/submission.csv

# 3. Validate (rank.py already self-validates, but you can re-run standalone)
python data/validate_submission.py outputs/submission.csv
```

If `candidates.jsonl.gz` is what you have (as shipped), either
`gunzip -k data/candidates.jsonl.gz` first, or pass the `.gz` path
directly — `data_loader.py` handles both transparently.

## Verified results (this repo, this environment)

The development sandbox used to build this repo has **no network access**,
so `sentence-transformers` could not be installed/downloaded here.
`embedding_engine.py` therefore automatically falls back to a TF-IDF+SVD
embedding (scikit-learn only) when sentence-transformers is unavailable —
this fallback is logged loudly and is **not** what should be used for your
actual graded submission; install `sentence-transformers` per
`requirements.txt` before you submit.

With that caveat, an end-to-end run on the **real, full 100,000-candidate
file** with the fallback backend measured:

- `precompute.py` (full 100K): **~3.2 minutes** (offline, not timed by the spec)
- `rank.py` (the graded, timed step): **~6-8 seconds**, self-validation passed
- Top-100 output: **0 tier-0 (noise-title) candidates**, **0 honeypots**
  (honeypot_score max 0.35, well under the 0.5 exclusion threshold),
  mean years-of-experience 6.55 (JD band is 5-9)
- Peak memory during `precompute.py`: comfortably under 4GB in this
  sandbox's constrained environment (a real 8-16GB laptop has significant
  headroom)

Swap in the real sentence-transformer backend before submitting — it will
be somewhat slower for `precompute.py` (embedding-bound) but `rank.py`'s
runtime is dominated by the same fast pandas/numpy scoring either way, so
the 5-minute budget is not at risk either way.

## Memory / performance guidance for an 8-16GB CPU-only Windows laptop

- **Local execution is fully feasible** for both phases. Nothing in this
  pipeline requires a GPU or exceeds 16GB.
- `data_loader.py` streams JSONL in configurable chunks (`--chunk-size`,
  default 10,000) rather than loading the whole file into memory at once.
- `embedding_engine.py` batches encoding (`--batch-size`, default 64);
  drop to 32 if you're tight on RAM — throughput loss is minor.
- If your laptop genuinely struggles with the embedding step, run
  `precompute.py` on Google Colab or Kaggle (free CPU/GPU runtime) and
  copy the resulting `data/candidates_enriched.parquet` and `models/*`
  artifacts back to your laptop — `rank.py` doesn't care where the
  artifacts were generated, and Colab isn't time/network-constrained the
  way the graded step is.
- Estimated `precompute.py` runtime with the real MiniLM model on a
  mid-range CPU laptop: roughly 20-45 minutes for 100K candidates
  (embedding-bound). This is not part of the graded 5-minute budget.
- `rank.py` itself uses only pandas/numpy vector ops over precomputed
  features — no model inference — so it stays fast (single-digit seconds
  to low tens of seconds) regardless of laptop specs.

## Project structure

```
ai-recruiter/
├── data/                          # candidates.jsonl, job_description.docx, enriched artifacts
├── models/                        # embeddings, FAISS index, cached sentence-transformer, jd_parsed.json
├── notebooks/                     # EDA (optional)
├── outputs/                       # submission.csv
├── src/
│   ├── data_loader.py             # Module 1
│   ├── jd_parser.py               # Module 2
│   ├── candidate_builder.py       # Module 3
│   ├── embedding_engine.py        # Module 4
│   ├── vector_search.py           # Module 5
│   ├── features.py                # Module 6
│   ├── ranker.py                  # Module 7
│   ├── llm_reranker.py            # Module 8 (local, not an API call — see note above)
│   ├── explainability.py          # Module 9
│   └── submission.py              # Module 10
├── precompute.py                  # offline phase entrypoint
├── rank.py                        # graded, timed entrypoint
├── requirements.txt
├── submission_metadata.yaml       # filled from submission_metadata_template.yaml — EDIT before submitting
└── README.md
```

## Honest limitations / what I'd improve with more time

- **Honeypot detection is heuristic, not exhaustive.** The spec describes
  ~80 honeypots in the full pool with "subtly impossible profiles" (e.g.
  years at a company founded after their claimed start date). We don't
  have company-founding-year data, so `features.compute_honeypot_score`
  detects the *general pattern class* (experience/tenure inconsistency,
  implausible seniority-vs-experience, suspicious skill claims) rather
  than every specific honeypot construction. On the full 100K run this
  caught 19 candidates above the 0.5 exclusion threshold and produced a
  0% honeypot rate in the final top-100 — but a company-founding-date
  lookup table (if such data were available) would tighten this further.
- **Title-tier mapping is manually curated** against the 47 titles
  observed in this specific dataset. It would need to be re-derived (or
  replaced with a more general title-embedding-similarity approach) for a
  different candidate pool where titles aren't a small closed set.
- **The local reranker (Module 8) is intentionally conservative** — it
  only nudges scores within a shortlist by up to ±0.08, rather than fully
  re-scoring, to stay auditable and avoid overriding the primary ranker's
  structured signal with a heuristic pass. A more sophisticated local
  small-model reranker (e.g. a distilled cross-encoder run entirely
  offline, still within the no-network/no-GPU/5-min budget) is the
  natural next step if evaluation showed the current local reranker
  wasn't pulling its weight.
