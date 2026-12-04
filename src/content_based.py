"""Goodreads Content-Based Filtering (TF-IDF + author tokens).

Algorithm copied without mathematical changes from recommend(1).py.
Run at the project root: python src/content_based.py --split validation
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from common import CandidateRanker, load_eval_users, load_metadata, parquet_chunks, positive_mask, save_and_evaluate, repo_path, RESULTS_DIR

class ContentBasedRecommender(CandidateRanker):
    def __init__(
        self,
        works: pd.DataFrame,
        catalog_ids: np.ndarray,
        author_weight: float = 0.5,
        max_features: int = 40_000,
    ):
        super().__init__(works, catalog_ids)
        if author_weight < 0:
            raise ValueError("author_weight cannot be negative")
        desc = works["description"].fillna("").astype(str)
        author = works["author_tokens"].fillna("").astype(str)
        desc_tf_idf = TfidfVectorizer(
            stop_words="english", max_features=max_features,
            min_df=2, max_df=0.95, dtype=np.float32,
        ).fit_transform(desc)
        pieces = [desc_tf_idf]
        if author_weight > 0 and author.str.strip().ne("").any():
            author_x = CountVectorizer(
                token_pattern=r"(?u)\b\w+\b", binary=True, dtype=np.float32,
            ).fit_transform(author)
            pieces.append(normalize(author_x, norm="l2") * author_weight)
        self.item_features = normalize(sparse.hstack(pieces, format="csr"), norm="l2")

    def recommend(
        self,
        eval_users: list[str],
        train_chunks: Iterable[pd.DataFrame],
        k: int = 10,
        batch_users: int = 64,
    ) -> pd.DataFrame:
        user_pos = {u: i for i, u in enumerate(eval_users)}
        seen: dict[str, set[int]] = defaultdict(set)
        pos_rows, pos_cols, pos_vals = [], [], []
        popularity = np.zeros(len(self.work_ids), dtype=np.float64)
        for chunk in train_chunks:
            ids = chunk["work_id"].astype(str)
            item_ix = self.item_index.get_indexer(ids)
            positive = positive_mask(chunk)
            valid = (item_ix >= 0)
            if np.any(valid & positive):
                popularity += np.bincount(
                    item_ix[valid & positive], minlength=len(self.work_ids),
                )
            # Only evaluation users need an explicit profile / seen history.
            uix = chunk["user_id"].astype(str).map(user_pos)
            chosen = valid & uix.notna().to_numpy()
            if not chosen.any():
                continue
            selected_users = chunk.loc[chosen, "user_id"].astype(str).to_numpy()
            selected_items = item_ix[chosen]
            for uid, wi in zip(selected_users, selected_items):
                seen[uid].add(int(wi))  # Includes unrated interactions.
            chosen_positive = chosen & positive
            if chosen_positive.any():
                pos_rows.append(uix[chosen_positive].astype(np.int32).to_numpy())
                pos_cols.append(item_ix[chosen_positive].astype(np.int32))
                ratings = pd.to_numeric(
                    chunk.loc[chosen_positive, "rating"], errors="coerce"
                ).to_numpy(dtype=np.float32)
                pos_vals.append(ratings - 3.0)  # rating=4 -> 1, rating=5 -> 2
        n_users, n_items = len(eval_users), len(self.work_ids)
        if pos_rows:
            P = sparse.csr_matrix(
                (np.concatenate(pos_vals), (np.concatenate(pos_rows), np.concatenate(pos_cols))),
                shape=(n_users, n_items), dtype=np.float32,
            )
        else:
            P = sparse.csr_matrix((n_users, n_items), dtype=np.float32)
        profiles = normalize(P @ self.item_features, norm="l2")
        # Popularity is used only as an explicit fallback for users with no positive-rated history.
        popular_scores = np.log1p(popularity).astype(np.float32)
        if popular_scores.max() > 0:
            popular_scores /= popular_scores.max()
        results = []
        fallback_users = 0
        for start in range(0, n_users, batch_users):
            end = min(start + batch_users, n_users)
            scores = (profiles[start:end] @ self.item_features.T).toarray().astype(np.float32)
            zero_profile = np.diff(profiles[start:end].indptr) == 0
            if zero_profile.any():
                scores[zero_profile] = popular_scores
                fallback_users += int(zero_profile.sum())
            results.append(self.rank_rows(eval_users[start:end], scores, seen, k))
        print(f"CBF: {fallback_users}/{n_users} users needed popularity fallback")
        return pd.concat(results, ignore_index=True)

def main() -> None:
    p = argparse.ArgumentParser(description="Goodreads work-level Content-Based Filtering")
    p.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "cbf")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--max-users", type=int, help="For quick debugging only; not final evaluation")
    p.add_argument("--batch-size", type=int, default=250_000)
    p.add_argument("--batch-users", type=int, default=64)
    p.add_argument("--author-weight", type=float, default=0.5)
    p.add_argument("--max-features", type=int, default=40_000)
    args = p.parse_args()
    args.data_dir = repo_path(args.data_dir)
    args.output_dir = repo_path(args.output_dir)
    if args.k < 1 or args.batch_users < 1 or args.batch_size < 1:
        p.error("--k, --batch-users and --batch-size must be positive")
    works, candidate_ids = load_metadata(args.data_dir)
    eval_users = load_eval_users(args.data_dir, args.split, args.max_users)
    print(f"Model=cbf, candidates={len(candidate_ids):,}, eval_users={len(eval_users):,}")
    chunks = parquet_chunks(args.data_dir / "train.parquet", args.batch_size)
    model = ContentBasedRecommender(
        works, candidate_ids, args.author_weight, args.max_features,
    )
    recommendations = model.recommend(eval_users, chunks, args.k, args.batch_users)
    save_and_evaluate(recommendations, args, "cbf", eval_users)


if __name__ == "__main__":
    main()
