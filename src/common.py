"""Shared I/O, masking, ranking and evaluation (identical to original recommend.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

TRAIN_COLUMNS = ["user_id", "work_id", "rating", "rating_count"]
OUTPUT_COLUMNS = ["user_id", "work_id", "score", "rank"]

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


def repo_path(value: str | Path) -> Path:
    """Resolve CLI paths relative to the repository, regardless of working directory."""
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path

def parquet_chunks(path: Path, batch_size: int = 250_000) -> Iterator[pd.DataFrame]:
    """Avoid loading the ~23.5M-row train parquet into a single DataFrame."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Install requirements: python -m pip install -r requirements.txt") from exc
    pf = pq.ParquetFile(path)
    missing = set(TRAIN_COLUMNS) - set(pf.schema.names)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    for batch in pf.iter_batches(batch_size=batch_size, columns=TRAIN_COLUMNS):
        yield batch.to_pandas()

def load_metadata(data_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    works_path, catalog_path = data_dir / "works.parquet", data_dir / "catalog.parquet"
    if not works_path.is_file() or not catalog_path.is_file():
        raise FileNotFoundError("Both works.parquet and catalog.parquet are required")
    works = pd.read_parquet(
        works_path,
        columns=["work_id", "title", "description", "author_tokens"],
    ).copy()
    works["work_id"] = works["work_id"].astype(str)
    if works["work_id"].duplicated().any():
        raise ValueError("works.parquet has duplicate work_id values")
    catalog = pd.read_parquet(catalog_path, columns=["work_id"])
    candidate_ids = catalog["work_id"].dropna().astype(str).drop_duplicates().to_numpy()
    works_ids = set(works["work_id"])
    missing = set(candidate_ids) - works_ids
    if missing:
        raise ValueError(f"{len(missing)} catalog work IDs have no metadata in works.parquet")
    return works, candidate_ids

def load_eval_users(data_dir: Path, split: str, max_users: int | None = None) -> list[str]:
    path = data_dir / f"{split}_eval_users.parquet"
    frame = pd.read_parquet(path, columns=["user_id"])
    ids = frame["user_id"].dropna().astype(str).drop_duplicates().tolist()
    if max_users is not None:
        ids = ids[:max_users]
    if not ids:
        raise ValueError(f"No evaluation users in {path}")
    return ids

def positive_mask(chunk: pd.DataFrame) -> np.ndarray:
    """Explicitly observed ratings >=4, NOT missing ratings encoded as zero."""
    nratings = pd.to_numeric(chunk["rating_count"], errors="coerce").fillna(0).to_numpy()
    rating = pd.to_numeric(chunk["rating"], errors="coerce").fillna(0).to_numpy()
    return (nratings > 0) & (rating >= 4.0) & np.isfinite(rating)

def explicit_mask(chunk: pd.DataFrame) -> np.ndarray:
    nratings = pd.to_numeric(chunk["rating_count"], errors="coerce").fillna(0).to_numpy()
    rating = pd.to_numeric(chunk["rating"], errors="coerce").fillna(0).to_numpy()
    return (nratings > 0) & (rating >= 1.0) & (rating <= 5.0) & np.isfinite(rating)

class CandidateRanker:
    def __init__(self, works: pd.DataFrame, catalog_ids: np.ndarray):
        self.work_ids = works["work_id"].astype(str).to_numpy()
        self.item_index = pd.Index(self.work_ids)
        self.catalog_ids = np.asarray(catalog_ids, dtype=str)
        self.catalog_indices = self.item_index.get_indexer(self.catalog_ids)
        if np.any(self.catalog_indices < 0):
            raise ValueError("Catalog and works IDs do not match")
        self.catalog_position = np.full(len(self.work_ids), -1, dtype=np.int32)
        self.catalog_position[self.catalog_indices] = np.arange(len(self.catalog_ids))

    def rank_rows(
        self,
        user_ids: list[str],
        scores: np.ndarray,
        seen_by_user: dict[str, set[int]],
        k: int,
        tie_breaker: np.ndarray | None = None,
    ) -> pd.DataFrame:
        rows: list[tuple[str, str, float, int]] = []
        tie_values = None
        if tie_breaker is not None:
            tie_breaker = np.asarray(tie_breaker, dtype=np.float32)
            if len(tie_breaker) != len(self.work_ids):
                raise ValueError("tie_breaker must have one value for each work")
            tie_values = tie_breaker[self.catalog_indices]
        for row_idx, uid in enumerate(user_ids):
            candidate_scores = np.asarray(scores[row_idx, self.catalog_indices], dtype=np.float32).copy()
            for i in seen_by_user.get(uid, ()):
                j = self.catalog_position[i]
                if j >= 0:
                    candidate_scores[j] = -np.inf
            finite = np.flatnonzero(np.isfinite(candidate_scores))
            if len(finite) == 0:
                continue
            n = min(k, len(finite))
            # Sort by score, then ID, so ties are resolved consistently.
            if tie_values is None:
                order = np.lexsort((self.catalog_ids[finite], -candidate_scores[finite]))
            else:
                order = np.lexsort((self.catalog_ids[finite], -tie_values[finite], -candidate_scores[finite]))
            for rank, pos in enumerate(finite[order[:n]], start=1):
                rows.append((uid, self.catalog_ids[pos], float(candidate_scores[pos]), rank))
        return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)

def evaluate(recs: pd.DataFrame, truth_path: Path, eval_users: list[str], k: int) -> dict:
    """Binary relevancy. Zero-positive test users are excluded from macro averages."""
    truth = pd.read_parquet(truth_path)
    if not {"user_id", "work_id"}.issubset(truth.columns):
        raise ValueError("Truth needs user_id and work_id columns")
    if "is_positive" in truth.columns:
        mask = truth["is_positive"].fillna(False).astype(bool)
    elif "rating" in truth.columns:
        mask = pd.to_numeric(truth["rating"], errors="coerce").ge(4)
        if "rating_count" in truth.columns:
            mask &= pd.to_numeric(truth["rating_count"], errors="coerce").gt(0)
    else:
        raise ValueError("Truth needs is_positive or rating; cannot infer relevance")
    pos = truth.loc[mask, ["user_id", "work_id"]].copy()
    pos["user_id"] = pos["user_id"].astype(str)
    pos["work_id"] = pos["work_id"].astype(str)
    relevance = pos.groupby("user_id")["work_id"].agg(lambda s: set(s)).to_dict()
    pred = recs.groupby("user_id", sort=False)["work_id"].agg(list).to_dict()
    recalls, ndcgs = [], []
    for uid in eval_users:
        gold = relevance.get(uid, set())
        if not gold:
            continue
        top = pred.get(uid, [])[:k]
        hits = [int(item in gold) for item in top]
        recalls.append(sum(hits) / len(gold))
        dcg = sum(hit / np.log2(i + 2) for i, hit in enumerate(hits))
        idcg = sum(1 / np.log2(i + 2) for i in range(min(len(gold), k)))
        ndcgs.append(dcg / idcg if idcg else 0.0)
    if not recalls:
        raise ValueError("No evaluation user has a positive truth item")
    return {"recall_at_k": float(np.mean(recalls)),
            "ndcg_at_k": float(np.mean(ndcgs)),
            "evaluated_users": len(recalls), "users_without_positives": len(eval_users)-len(recalls)}

def save_and_evaluate(recommendations: pd.DataFrame, args, model_name: str, eval_users: list[str]) -> None:
    """Keep the output file name and evaluation messages unchanged."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_debug{len(eval_users)}" if args.max_users is not None else ""
    output_path = args.output_dir / f"{model_name}_{args.split}_top{args.k}{suffix}.csv"
    recommendations.to_csv(output_path, index=False)
    print(f"Saved {len(recommendations):,} rows to {output_path}")
    truth_path = args.data_dir / f"{args.split}_truth.parquet"
    if truth_path.exists():
        scores = evaluate(recommendations, truth_path, eval_users, args.k)
        print(f"Recall@{args.k}: {scores['recall_at_k']:.6f}")
        print(f"NDCG@{args.k}:   {scores['ndcg_at_k']:.6f}")
        print(f"Evaluated users: {scores['evaluated_users']:,} "
              f"(no positives: {scores['users_without_positives']:,})")
