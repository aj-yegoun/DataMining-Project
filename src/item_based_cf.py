"""Goodreads Item-Based Collaborative Filtering (adjusted cosine).

Algorithm copied without mathematical changes from recommend(1).py.
Includes confidence_reg=0.1 and bias_reg=25 baseline from validated run.
Run at the project root: python src/item_based_cf.py --split validation
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse

from common import CandidateRanker, explicit_mask, load_eval_users, load_metadata, parquet_chunks, save_and_evaluate, repo_path, RESULTS_DIR

class ItemBasedCFRecommender(CandidateRanker):
    def __init__(self, works: pd.DataFrame, catalog_ids: np.ndarray):
        super().__init__(works, catalog_ids)
        self.seen: dict[str, set[int]] = defaultdict(set)

    def fit(
        self,
        train_chunks: Iterable[pd.DataFrame],
        eval_users: list[str],
        neighbors: int = 50,
        block_size: int = 32,
        min_common: int = 3,
        shrinkage: float = 10.0,
        bias_reg: float = 25.0,
    ) -> None:
        if neighbors < 1 or block_size < 1 or min_common < 1 or shrinkage < 0 or bias_reg < 0:
            raise ValueError("Invalid item CF hyperparameters")
        wanted_users = set(eval_users)
        u_to_ix: dict[str, int] = {}
        rows_list, cols_list, ratings_list = [], [], []
        explicit_count = 0
        for chunk in train_chunks:
            ids = chunk["work_id"].astype(str)
            wi = self.item_index.get_indexer(ids)
            valid = wi >= 0
            if not valid.any():
                continue
            all_users = chunk["user_id"].astype(str).to_numpy()
            eval_mask = valid & chunk["user_id"].astype(str).isin(wanted_users).to_numpy()
            for uid, idx in zip(all_users[eval_mask], wi[eval_mask]):
                self.seen[uid].add(int(idx))
            mask = valid & explicit_mask(chunk)
            if not mask.any():
                continue
            users = all_users[mask]
            # Factorize within the batch and map unique IDs to global row IDs.
            inverse, unique = pd.factorize(users, sort=False)
            global_rows = np.empty(len(unique), dtype=np.int32)
            for i, uid in enumerate(unique):
                if uid not in u_to_ix:
                    u_to_ix[uid] = len(u_to_ix)
                global_rows[i] = u_to_ix[uid]
            rows_list.append(global_rows[inverse])
            cols_list.append(wi[mask].astype(np.int32))
            ratings = pd.to_numeric(chunk.loc[mask, "rating"], errors="coerce")
            ratings_list.append(ratings.to_numpy(dtype=np.float32))
            explicit_count += int(mask.sum())
        if not rows_list:
            raise ValueError("No explicit 1-5 ratings found in train.parquet")
        n_users, n_items = len(u_to_ix), len(self.work_ids)
        row_idx = np.concatenate(rows_list)
        col_idx = np.concatenate(cols_list)
        values = np.concatenate(ratings_list)
        del rows_list, cols_list, ratings_list
        R = sparse.coo_matrix(
            (values, (row_idx, col_idx)), shape=(n_users, n_items), dtype=np.float32,
        ).tocsr()
        if R.nnz != explicit_count:
            raise ValueError("Duplicate (user_id, work_id) ratings found; clean duplicates first")
        self.R = R
        self.user_index = u_to_ix
        self.global_mean = float(values.mean())
        user_count = np.diff(R.indptr).astype(np.float32)
        self.user_mean = np.asarray(R.sum(axis=1)).ravel() / np.maximum(user_count, 1)
        item_count = np.bincount(R.indices, minlength=n_items)
        item_sum = np.bincount(R.indices, weights=R.data, minlength=n_items)
        self.item_count = item_count.astype(np.float32)
        # Shrink unreliable low-support item mean toward the global mean.
        self.item_bias = ((item_sum - item_count * self.global_mean)
                          / (item_count + bias_reg + 1e-12)).astype(np.float32)
        # Adjusted cosine similarity: user-center only *observed* ratings;
        # unknown cells remain missing, rather than negative zero ratings.
        
        centered = R.copy()
        centered.data -= np.repeat(self.user_mean, np.diff(R.indptr))
        X = centered.T.tocsr()
        norm = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        X = sparse.diags(
            np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0),
            format="csr",
        ) @ X
        binary = R.copy()
        binary.data[:] = 1.0
        B = binary.T.tocsr()
        r_out, c_out, v_out = [], [], []
        t0 = time.time()
        for start in range(0, n_items, block_size):
            end = min(start + block_size, n_items)
            sim = (X[start:end] @ X.T).tocsr()
            common = (B[start:end] @ B.T).tocsr()
            # Discard pairs with too few co-raters; shrink unstable similarities.
            common.data[:] = np.where(
                common.data >= min_common,
                common.data / (common.data + shrinkage), 0.0,
            )
            sim = sim.multiply(common).tocsr()
            sim.setdiag(0)
            sim.eliminate_zeros()
            for row in range(end - start):
                left, right = sim.indptr[row], sim.indptr[row + 1]
                idx = sim.indices[left:right]
                vals = sim.data[left:right]
                eligible = vals > 0  # Only positively similar neighbors by default.
                idx, vals = idx[eligible], vals[eligible]
                if not len(vals):
                    continue
                if len(vals) > neighbors:
                    keep = np.argpartition(vals, -neighbors)[-neighbors:]
                    idx, vals = idx[keep], vals[keep]
                r_out.extend([start + row] * len(idx))
                c_out.extend(idx.tolist())
                v_out.extend(vals.tolist())
            if start == 0 or ((start // block_size) + 1) % 50 == 0 or end == n_items:
                print(f"ItemCF similarity {end:,}/{n_items:,} items; {time.time()-t0:.1f}s")
        self.S = sparse.coo_matrix(
            (np.asarray(v_out, dtype=np.float32), (r_out, c_out)),
            shape=(n_items, n_items), dtype=np.float32,
        ).tocsr()
        self.S_T = self.S.T.tocsr()
        self.absS_T = self.S_T.copy()
        self.absS_T.data = np.abs(self.absS_T.data)
        print(f"ItemCF fit: {n_users:,} users, {n_items:,} items, {R.nnz:,} ratings")
        print(f"ItemCF: {self.S.nnz:,} positive item-neighbor edges; "
              f"{np.count_nonzero(np.diff(self.S.indptr)):,} items have neighbors")

    def recommend(
        self, eval_users: list[str], k: int = 10, batch_users: int = 64,
    ) -> pd.DataFrame:
        if not hasattr(self, "S"):
            raise RuntimeError("Call fit() before recommend()")
        results = []
        n_items = len(self.work_ids)
        for start in range(0, len(eval_users), batch_users):
            group = eval_users[start:start + batch_users]
            known_pairs = [(r, self.user_index[uid]) for r, uid in enumerate(group) if uid in self.user_index]
            if known_pairs:
                sel_rows, sel_cols = zip(*known_pairs)
                selector = sparse.csr_matrix(
                    (np.ones(len(known_pairs), dtype=np.float32), (sel_rows, sel_cols)),
                    shape=(len(group), self.R.shape[0]),
                )
                observed = (selector @ self.R).tocsr()
            else:
                observed = sparse.csr_matrix((len(group), n_items), dtype=np.float32)
            means = np.asarray([
                self.user_mean[self.user_index[uid]] if uid in self.user_index else self.global_mean
                for uid in group
            ], dtype=np.float32)
            # b_ui = global_mean + user_bias + item_bias = user_mean + item_bias
            base = means[:, None] + self.item_bias[None, :]
            residual = observed.copy()
            residual.data -= np.repeat(means, np.diff(observed.indptr))
            residual.data -= self.item_bias[residual.indices]
            numerator = (residual @ self.S_T).toarray()
            binary = observed.copy()
            binary.data[:] = 1.0
            denominator = (binary @ self.absS_T).toarray()
            confidence_reg = 0.1

            scores = base + np.divide(
                numerator,
                denominator + confidence_reg,
                out=np.zeros_like(numerator, dtype=np.float32),
                where=denominator > 1e-12,
            )
            # Do NOT clip at 5 before Top-K ranking: saturation creates massive ties,
            # making results depend on lexicographically small work IDs.
            # These are unbounded RANKING scores, not calibrated rating predictions.
            if start == 0:
                candidate_sample = scores[:, self.catalog_indices]
                print(f"ItemCF raw ranking scores (first batch): "
                      f"min={np.min(candidate_sample):.3f}, "
                      f"median={np.median(candidate_sample):.3f}, "
                      f"max={np.max(candidate_sample):.3f}, "
                      f"fraction>=5={np.mean(candidate_sample >= 5.0):.2%}")
            results.append(self.rank_rows(group, scores, self.seen, k,
                                          tie_breaker=self.item_count))
        return pd.concat(results, ignore_index=True)

def main() -> None:
    p = argparse.ArgumentParser(description="Goodreads work-level Item-Based Collaborative Filtering")
    p.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "itemcf")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--max-users", type=int, help="For quick debugging only; not final evaluation")
    p.add_argument("--batch-size", type=int, default=250_000)
    p.add_argument("--batch-users", type=int, default=64)
    p.add_argument("--neighbors", type=int, default=50)
    p.add_argument("--block-size", type=int, default=32)
    p.add_argument("--min-common", type=int, default=3)
    p.add_argument("--shrinkage", type=float, default=10.0)
    p.add_argument("--bias-reg", type=float, default=25.0,
                   help="Regularization strength for item-mean bias (itemCF)")
    args = p.parse_args()
    args.data_dir = repo_path(args.data_dir)
    args.output_dir = repo_path(args.output_dir)
    if args.k < 1 or args.batch_users < 1 or args.batch_size < 1:
        p.error("--k, --batch-users and --batch-size must be positive")
    works, candidate_ids = load_metadata(args.data_dir)
    eval_users = load_eval_users(args.data_dir, args.split, args.max_users)
    print(f"Model=itemcf, candidates={len(candidate_ids):,}, eval_users={len(eval_users):,}")
    chunks = parquet_chunks(args.data_dir / "train.parquet", args.batch_size)
    model = ItemBasedCFRecommender(works, candidate_ids)
    model.fit(chunks, eval_users, args.neighbors, args.block_size,
              args.min_common, args.shrinkage, args.bias_reg)
    recommendations = model.recommend(eval_users, args.k, args.batch_users)
    save_and_evaluate(recommendations, args, "itemcf", eval_users)


if __name__ == "__main__":
    main()
