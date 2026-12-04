"""Biased explicit-feedback matrix factorization; full-catalog Top-10 recommendation."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from common import repo_path, RESULTS_DIR

import numpy as np
import torch
from torch import nn


class MatrixFactorization(nn.Module):
    def __init__(self, n_users, n_items, factors, mean):
        super().__init__()
        self.user_factors = nn.Embedding(n_users, factors, sparse=True)
        self.item_factors = nn.Embedding(n_items, factors, sparse=True)
        self.user_bias = nn.Embedding(n_users, 1, sparse=True)
        self.item_bias = nn.Embedding(n_items, 1, sparse=True)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        nn.init.normal_(self.user_factors.weight, std=0.05)
        nn.init.normal_(self.item_factors.weight, std=0.05)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def objective(self, users, items, ratings, reg, reg_factors, reg_item_bias, reg_item_factors):
        p = self.user_factors(users)
        q = self.item_factors(items)
        bu = self.user_bias(users).squeeze(-1)
        bi = self.item_bias(items).squeeze(-1)
        prediction = self.mean + bu + bi + (p * q).sum(dim=1)
        mse = (prediction - ratings).square().mean()
        user_factor_penalty = p.square().sum(dim=1).mean()
        item_factor_penalty = q.square().sum(dim=1).mean()

        user_bias_penalty = bu.square().mean()
        item_bias_penalty = bi.square().mean()

        loss = (
            mse
            + reg_factors * user_factor_penalty
            + reg_item_factors * item_factor_penalty
            + reg * user_bias_penalty
            + reg_item_bias * item_bias_penalty
        )

        return loss, mse

    @torch.no_grad()
    def scores(self, users):
        return (self.user_factors(users) @ self.item_factors.weight.T
                + self.user_bias(users) + self.item_bias.weight.T + self.mean)


def open_data(data):
    import duckdb
    db = duckdb.connect()
    db.execute("SET threads=4")
    db.execute("SET memory_limit='4GB'")
    db.read_parquet(str(data / "train.parquet")).create_view("train")
    db.read_parquet(str(data / "catalog.parquet")).create_view("catalog")
    db.execute("""CREATE TEMP TABLE user_map AS
        SELECT user_id, CAST(row_number() OVER (ORDER BY user_id)-1 AS INTEGER) AS u
        FROM (SELECT DISTINCT user_id FROM train)""")
    db.execute("""CREATE TEMP TABLE item_map AS
        SELECT work_id, CAST(row_number() OVER (ORDER BY work_id)-1 AS INTEGER) AS i
        FROM catalog""")
    users = db.execute("SELECT user_id FROM user_map ORDER BY u").fetchnumpy()["user_id"]
    items = db.execute("SELECT work_id FROM item_map ORDER BY i").fetchnumpy()["work_id"]
    print(f"Train users={len(users):,}, catalog={len(items):,}", flush=True)
    return db, np.asarray(users), np.asarray(items)


def train(args, device):
    db, users, items = open_data(args.data)
    try:
        data = db.execute("""SELECT u, i, CAST(rating AS FLOAT) AS rating
            FROM train JOIN user_map USING(user_id) JOIN item_map USING(work_id)
            WHERE rating_count > 0 AND rating BETWEEN 1 AND 5 AND isfinite(rating)
            ORDER BY u, i""").fetchnumpy()
    finally:
        db.close()
    if len(data['rating']) == 0:
        raise ValueError('No explicit training ratings')
    mean = float(np.mean(data['rating'], dtype=np.float64))
    u = torch.as_tensor(np.asarray(data['u']), dtype=torch.long, device=device)
    i = torch.as_tensor(np.asarray(data['i']), dtype=torch.long, device=device)
    r = torch.as_tensor(np.asarray(data['rating']), dtype=torch.float32, device=device)
    del data
    model = MatrixFactorization(len(users), len(items), args.factors, mean).to(device)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    n = len(r)
    print(f"Explicit ratings={n:,}, mean={mean:.5f}, factors={args.factors}, "
          f"lr={args.lr}, reg={args.reg}, batch={args.batch_size}, device={device}", flush=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        order = torch.randperm(n, device=device)
        total_mse = torch.zeros((), device=device)
        total_loss = torch.zeros((), device=device)
        for step, idx in enumerate(order.split(args.batch_size), 1):
            optimizer.zero_grad(set_to_none=True)
            loss, mse = model.objective(
                u[idx], i[idx], r[idx],
                args.reg,
                args.reg_factors,
                args.reg_item_bias,
                args.reg_item_factors
            )
            loss.backward()
            optimizer.step()
            total_mse += mse.detach() * len(idx)
            total_loss += loss.detach() * len(idx)
            if step % 250 == 0:
                print(f"Epoch {epoch}/{args.epochs}: batch {step}/{math.ceil(n/args.batch_size)}, "
                      f"batch RMSE={mse.detach().sqrt().item():.4f}", flush=True)
        rmse = (total_mse / n).sqrt().item()
        loss = (total_loss / n).item()
        if not math.isfinite(rmse) or not math.isfinite(loss):
            raise RuntimeError('Non-finite training loss')
        history.append({'epoch': epoch, 'train_rmse': rmse, 'train_objective': loss})
        print(f"Epoch {epoch}: train RMSE={rmse:.6f}, objective={loss:.6f}, "
              f"seconds={time.monotonic()-start:.1f}", flush=True)
        if epoch in args.save_epochs or epoch == args.epochs:
            path = args.out / ("mf_model.pt" if epoch == args.epochs else f"mf_epoch{epoch:02d}.pt")
            tmp = path.with_suffix('.pt.tmp')
            torch.save({'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        'users': users.tolist(), 'items': items.tolist(),
                        'factors': args.factors, 'mean': mean, 'epoch': epoch,
                        'lr': args.lr,
                        'reg': args.reg,
                        'reg_factors': args.reg_factors,
                        'reg_item_bias': args.reg_item_bias,
                        'reg_item_factors': args.reg_item_factors,
                        'batch_size': args.batch_size,
                        'seed': args.seed, 'history': history}, tmp)
            tmp.replace(path)
            print(f"Saved: {path}", flush=True)
    print('MF TRAINING COMPLETE', flush=True)


@torch.no_grad()
def recommend(args, device):
    import pyarrow as pa
    import pyarrow.parquet as pq
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    db, users, items = open_data(args.data)
    try:
        if users.tolist() != ckpt['users'] or items.tolist() != ckpt['items']:
            raise ValueError('Checkpoint user/item IDs do not match data')
        db.read_parquet(str(args.data / f'{args.split}_eval_users.parquet')).create_view('eval_users')
        eval_count = db.execute('SELECT count(*) FROM eval_users').fetchone()[0]
        eval_idx = np.asarray(db.execute('SELECT u FROM eval_users JOIN user_map USING(user_id) ORDER BY u').fetchnumpy()['u'])
        if len(eval_idx) != eval_count or len(np.unique(eval_idx)) != eval_count:
            raise ValueError('Evaluation users missing or duplicated')
        # Mask all train interactions, including unrated ones, within the candidate catalog.
        seen = db.execute('''SELECT u, i FROM train JOIN user_map USING(user_id)
            JOIN item_map USING(work_id) JOIN eval_users USING(user_id) ORDER BY u, i''').fetchnumpy()
    finally:
        db.close()
    seen_u, seen_i = np.asarray(seen['u']), np.asarray(seen['i'])
    offsets = np.empty(len(users) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(np.bincount(seen_u, minlength=len(users)), out=offsets[1:])
    del seen, seen_u
    model = MatrixFactorization(len(users), len(items), ckpt['factors'], ckpt['mean'])
    model.load_state_dict(ckpt['model'])
    model.to(device).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"mf_{args.split}_top10.parquet"
    tmp = path.with_suffix('.parquet.tmp')
    schema = pa.schema([('user_id', pa.string()), ('work_id', pa.string()),
                        ('score', pa.float32()), ('rank', pa.int32())])
    print(f"Ranking {len(eval_idx):,} {args.split} users against {len(items):,} items", flush=True)
    with pq.ParquetWriter(tmp, schema, compression='snappy') as writer:
        for start in range(0, len(eval_idx), args.score_batch):
            batch = eval_idx[start:start+args.score_batch]
            scores = model.scores(torch.as_tensor(batch, dtype=torch.long, device=device))
            lengths = offsets[batch+1] - offsets[batch]
            if np.any(len(items) - lengths < 10):
                raise ValueError('Fewer than ten unseen candidates')
            row_idx = np.repeat(np.arange(len(batch)), lengths)
            if len(row_idx):
                cols = np.concatenate([seen_i[offsets[x]:offsets[x+1]] for x in batch])
                scores[torch.as_tensor(row_idx, device=device),
                       torch.as_tensor(cols, dtype=torch.long, device=device)] = -torch.inf
            # Stable descending sort ensures work_id ASC for exact ties (item map is sorted).
            # Fast topk identifies the cutoff; stable sorting only the boundary-tie rows.
            vals, idx = torch.topk(scores, 11, dim=1, sorted=True)
            boundary = vals[:, 9] == vals[:, 10]
            idx = idx[:, :10].clone()
            if boundary.any():
                idx[boundary] = torch.argsort(scores[boundary], dim=1, descending=True, stable=True)[:, :10]
            idx = idx.sort(dim=1).values
            vals = scores.gather(1, idx)
            order = torch.argsort(vals, dim=1, descending=True, stable=True)
            idx, vals = idx.gather(1, order), vals.gather(1, order)
            if not torch.isfinite(vals).all():
                raise ValueError('Invalid recommendation scores')
            idx = idx.cpu().numpy().reshape(-1)
            vals = vals.cpu().numpy().reshape(-1)
            table = pa.Table.from_arrays([
                pa.array(np.repeat(users[batch], 10), type=pa.string()),
                pa.array(items[idx], type=pa.string()),
                pa.array(vals, type=pa.float32()),
                pa.array(np.tile(np.arange(1, 11, dtype=np.int32), len(batch)), type=pa.int32())], schema=schema)
            writer.write_table(table)
            if start == 0 or (start // args.score_batch + 1) % 100 == 0:
                print(f"Ranked {min(start+len(batch),len(eval_idx)):,}/{len(eval_idx):,}", flush=True)
    tmp.replace(path)
    print(f"Saved {len(eval_idx)*10:,} recommendations: {path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['train', 'recommend'], required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, default=RESULTS_DIR / 'mf')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--factors', type=int, default=64)
    p.add_argument('--lr', type=float, default=0.005)
    p.add_argument('--reg', type=float, default=0.02)
    p.add_argument('--reg-factors', type=float, default=None)
    p.add_argument('--reg-item-bias', type=float, default=None)
    p.add_argument('--reg-item-factors', type=float, default=None)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--save-epochs', type=int, nargs='+', default=[2, 4, 6])
    p.add_argument('--batch-size', type=int, default=8192)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--score-batch', type=int, default=256)
    args = p.parse_args()
    args.data = repo_path(args.data)
    args.out = repo_path(args.out)
    if args.checkpoint is not None:
        args.checkpoint = repo_path(args.checkpoint)

    if args.reg_factors is None:
        args.reg_factors = args.reg

    if args.reg_item_bias is None:
        args.reg_item_bias = args.reg

    if args.reg_item_factors is None:
        args.reg_item_factors = args.reg_factors

    if (
        not math.isfinite(args.reg_item_factors)
        or args.reg_item_factors < 0
    ):
        p.error('Invalid item factor regularization')

    for value in [
        args.reg,
        args.reg_factors,
        args.reg_item_bias
    ]:
        if not math.isfinite(value) or value < 0:
            p.error('Invalid regularization coefficient')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable; select a GPU runtime in Colab')
    if args.mode == 'recommend' and args.checkpoint is None:
        p.error('--checkpoint required for recommendation')
    if min(args.factors, args.epochs, args.batch_size, args.score_batch) <= 0 or args.lr <= 0 or args.reg < 0:
        p.error('Invalid hyperparameters')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if args.mode == 'train':
        train(args, device)
    else:
        recommend(args, device)


if __name__ == '__main__':
    main()
