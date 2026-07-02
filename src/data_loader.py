"""
Module 1 — Data Loader
=======================
Streams candidates.jsonl (100K records, ~465MB uncompressed) without ever
holding the raw text of the whole file in memory at once. Each line is
parsed, lightly validated, and yielded/flattened into a row dict suitable
for a pandas DataFrame.

Design notes
------------
- We use a line-by-line generator (`iter_candidates`) rather than
  `json.load()`-ing the whole file, so peak memory is O(1) w.r.t. file size.
- `load_candidates_df` consumes the generator in chunks and concatenates,
  which keeps a progress bar responsive and lets the caller bound memory
  with `chunk_size` if needed on an 8GB machine.
- Malformed lines are logged and skipped rather than crashing the whole
  pipeline — a production ranking job on an external data drop should be
  defensive about a handful of bad rows.
- Supports both plain `.jsonl` and gzipped `.jsonl.gz` transparently, since
  the hackathon bundle ships the gzipped file to participants.
"""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm is a soft dependency
    def tqdm(iterable, *args, **kwargs):
        return iterable

logger = logging.getLogger(__name__)


def _open_maybe_gzip(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def count_lines(path: str | Path) -> int:
    """Fast line count for progress-bar totals. O(file size) but no JSON parsing."""
    path = Path(path)
    with _open_maybe_gzip(path) as f:
        return sum(1 for line in f if line.strip())


def iter_candidates(path: str | Path, limit: Optional[int] = None) -> Iterator[dict]:
    """
    Stream-parse candidates.jsonl one record at a time.

    Yields raw candidate dicts as they appear in the file. Skips and logs
    lines that fail JSON parsing or are missing the required top-level
    `candidate_id` key, instead of raising.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Candidate file not found: {path}")

    n_yielded = 0
    n_bad = 0
    with _open_maybe_gzip(path) as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                n_bad += 1
                logger.warning("Skipping malformed JSON at line %d: %s", line_no, e)
                continue

            if "candidate_id" not in record:
                n_bad += 1
                logger.warning("Skipping line %d: missing candidate_id", line_no)
                continue

            yield record
            n_yielded += 1
            if limit is not None and n_yielded >= limit:
                break

    if n_bad:
        logger.warning("Finished streaming %s: %d bad/skipped lines", path, n_bad)


def _flatten(record: dict) -> dict:
    """
    Flatten one candidate JSON record into a single-level dict for a
    DataFrame row. Nested structures we need for feature engineering
    (career_history, skills, redrob_signals, education) are kept as
    Python objects in their own columns rather than exploded, since
    features.py needs the full nested structure per candidate.
    """
    profile = record.get("profile", {}) or {}
    signals = record.get("redrob_signals", {}) or {}

    return {
        "candidate_id": record.get("candidate_id"),
        "anonymized_name": profile.get("anonymized_name"),
        "headline": profile.get("headline", ""),
        "summary": profile.get("summary", ""),
        "location": profile.get("location", ""),
        "country": profile.get("country", ""),
        "years_of_experience": profile.get("years_of_experience", 0.0),
        "current_title": profile.get("current_title", ""),
        "current_company": profile.get("current_company", ""),
        "current_company_size": profile.get("current_company_size", ""),
        "current_industry": profile.get("current_industry", ""),
        "career_history": record.get("career_history", []) or [],
        "education": record.get("education", []) or [],
        "skills": record.get("skills", []) or [],
        "certifications": record.get("certifications", []) or [],
        "languages": record.get("languages", []) or [],
        "redrob_signals": signals,
    }


def load_candidates_df(
    path: str | Path,
    chunk_size: int = 10_000,
    limit: Optional[int] = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """
    Load candidates.jsonl into a pandas DataFrame, streaming in chunks.

    Memory behavior: only `chunk_size` flattened records are buffered as
    Python dicts at any moment before being appended into a list of
    DataFrames, which are concatenated once at the end. For 100K
    candidates with chunk_size=10_000 this comfortably fits an 8GB laptop
    (~1.5-2.5GB peak for the DataFrame with nested-object columns).
    """
    path = Path(path)
    total = count_lines(path) if show_progress else None

    chunks: list[pd.DataFrame] = []
    buffer: list[dict] = []

    iterator = iter_candidates(path, limit=limit)
    pbar = tqdm(iterator, total=total, desc="Loading candidates", disable=not show_progress)

    for record in pbar:
        buffer.append(_flatten(record))
        if len(buffer) >= chunk_size:
            chunks.append(pd.DataFrame(buffer))
            buffer = []

    if buffer:
        chunks.append(pd.DataFrame(buffer))

    if not chunks:
        logger.warning("No candidates loaded from %s", path)
        return pd.DataFrame()

    df = pd.concat(chunks, ignore_index=True)
    logger.info("Loaded %d candidates from %s", len(df), path)

    # Basic dtype hygiene
    df["years_of_experience"] = pd.to_numeric(df["years_of_experience"], errors="coerce").fillna(0.0)
    df = df.drop_duplicates(subset="candidate_id", keep="first").reset_index(drop=True)

    return df


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ap = argparse.ArgumentParser(description="Smoke-test the candidate data loader")
    ap.add_argument("--candidates", required=True, help="Path to candidates.jsonl or .jsonl.gz")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    df = load_candidates_df(args.candidates, limit=args.limit)
    print(df[["candidate_id", "current_title", "years_of_experience"]].head(10))
    print(f"\nTotal rows: {len(df)}")
