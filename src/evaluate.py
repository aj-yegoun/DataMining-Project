"""Evaluate full-catalog Goodreads Top-10 recommendation files with shared metrics."""
import argparse
import csv
import math
from pathlib import Path
from common import repo_path, REPO_ROOT

import duckdb


def scalar(db, sql):
    return db.execute(sql).fetchall()[0][0]


def require_zero(db, label, sql):
    n = scalar(db, sql)
    if n != 0:
        raise ValueError(f"{label}: {n:,} violations")


def prepare(db, data, split, head_fraction):
    for name, filename in (("train", "train"), ("catalog", "catalog"),
                           ("users", f"{split}_eval_users"),
                           ("truth", f"{split}_truth")):
        db.read_parquet(str(data / f"{filename}.parquet")).create_view(name)
    require_zero(db, "Invalid catalog IDs", "SELECT count(*)-count(DISTINCT work_id) FROM catalog")
    require_zero(db, "Invalid evaluation user IDs", "SELECT count(*)-count(DISTINCT user_id) FROM users")
    require_zero(db, "Invalid truth rows", """SELECT count(*) FROM truth WHERE
        user_id IS NULL OR work_id IS NULL OR rating IS NULL OR NOT isfinite(rating)
        OR rating NOT BETWEEN 4 AND 5""")
    require_zero(db, "Duplicate truth pairs", """SELECT count(*) FROM
        (SELECT user_id, work_id FROM truth GROUP BY 1,2 HAVING count(*)>1)""")
    require_zero(db, "Truth outside catalog", "SELECT count(*) FROM truth ANTI JOIN catalog USING(work_id)")
    require_zero(db, "Truth outside evaluation users", "SELECT count(*) FROM truth ANTI JOIN users USING(user_id)")
    require_zero(db, "Users without truth", "SELECT count(*) FROM users ANTI JOIN truth USING(user_id)")
    require_zero(db, "Truth overlaps train", "SELECT count(*) FROM truth SEMI JOIN train USING(user_id,work_id)")
    db.execute("""CREATE TEMP TABLE ranked AS
        WITH counts AS (SELECT work_id, count(DISTINCT user_id) AS readers
                        FROM train WHERE any_is_read GROUP BY work_id)
        SELECT work_id, row_number() OVER (ORDER BY coalesce(readers,0) DESC, work_id ASC) AS pos
        FROM catalog LEFT JOIN counts USING(work_id)""")
    catalog_size = scalar(db, "SELECT count(*) FROM ranked")
    head_size = math.ceil(catalog_size * head_fraction)
    if not 0 < head_size < catalog_size:
        raise ValueError("Head and Tail must both be nonempty")
    db.execute("CREATE TEMP TABLE items AS SELECT work_id, pos > ? AS is_tail FROM ranked", [head_size])
    db.execute("""CREATE TEMP TABLE labels AS
        SELECT t.user_id, count(*) AS n, count(*) FILTER (WHERE i.is_tail) AS nt
        FROM truth t JOIN items i USING(work_id) GROUP BY t.user_id""")
    db.execute("""CREATE TEMP TABLE ideals AS
        SELECT i, sum(1.0/log2(1+i)) OVER (ORDER BY i) AS idcg FROM range(1,11) k(i)""")
    user_count = scalar(db, "SELECT count(*) FROM users")
    if not user_count:
        raise ValueError("No evaluation users")
    return catalog_size, head_size, user_count


def evaluate(db, path, catalog_size, head_size, user_count):
    if path.suffix.lower() == ".csv":
        db.read_csv(str(path), all_varchar=True, header=True).create_view("raw_recs", replace=True)
    elif path.suffix.lower() == ".parquet":
        db.read_parquet(str(path)).create_view("raw_recs", replace=True)
    else:
        raise ValueError(f"Expected CSV or Parquet: {path}")
    db.execute("""CREATE OR REPLACE TEMP TABLE recs AS SELECT
        CAST(user_id AS VARCHAR) AS user_id, CAST(work_id AS VARCHAR) AS work_id,
        try_cast(rank AS DOUBLE) AS rank FROM raw_recs""")
    require_zero(db, "Invalid IDs or ranks", """SELECT count(*) FROM recs WHERE
        user_id IS NULL OR work_id IS NULL OR rank IS NULL OR NOT isfinite(rank)
        OR rank NOT BETWEEN 1 AND 10 OR rank != floor(rank)""")
    require_zero(db, "Invalid Top-10 lists", """SELECT count(*) FROM
        (SELECT user_id FROM recs GROUP BY user_id HAVING count(*)!=10
        OR count(DISTINCT work_id)!=10 OR count(DISTINCT rank)!=10)""")
    require_zero(db, "Unexpected users", "SELECT count(*) FROM recs ANTI JOIN users USING(user_id)")
    require_zero(db, "Missing users", "SELECT count(*) FROM users ANTI JOIN recs USING(user_id)")
    require_zero(db, "Recommendations outside catalog", "SELECT count(*) FROM recs ANTI JOIN items USING(work_id)")
    require_zero(db, "Recommendations overlap train", "SELECT count(*) FROM recs SEMI JOIN train USING(user_id,work_id)")
    exposure = db.execute("""SELECT count(*), count(DISTINCT r.work_id),
        count(DISTINCT r.work_id) FILTER (WHERE i.is_tail),
        avg(CAST(i.is_tail AS INTEGER))
        FROM recs r JOIN items i USING(work_id)""").fetchall()[0]
    rows, works, tails, tail_at_10 = exposure
    if rows != user_count * 10:
        raise ValueError("Recommendation row count mismatch")
    accuracy = db.execute("""WITH hits AS (
        SELECT r.user_id, count(t.work_id) AS h,
            count(t.work_id) FILTER (WHERE i.is_tail) AS ht,
            sum(CASE WHEN t.work_id IS NOT NULL THEN 1.0/log2(1+r.rank) ELSE 0.0 END) AS dcg
        FROM recs r JOIN items i USING(work_id)
        LEFT JOIN truth t ON r.user_id=t.user_id AND r.work_id=t.work_id
        GROUP BY r.user_id
    ) SELECT count(*), avg(h::DOUBLE/n), avg(dcg/idcg),
        avg(ht::DOUBLE/nullif(nt,0)), count(*) FILTER (WHERE nt>0)
    FROM labels JOIN hits USING(user_id) JOIN ideals ON i=least(n,10)""").fetchall()[0]
    users, recall, ndcg, tail_recall, tail_users = accuracy
    if users != user_count:
        raise ValueError("Accuracy evaluation population mismatch")
    return dict(users=users, recommendation_rows=rows, catalog_size=catalog_size,
                head_size=head_size, tail_size=catalog_size-head_size,
                recommended_works=works, recommended_tail_works=tails,
                catalog_coverage=works/catalog_size, tail_coverage=tails/(catalog_size-head_size),
                tail_at_10=tail_at_10, recall_at_10=recall, ndcg_at_10=ndcg,
                tail_recall_at_10=tail_recall, tail_eval_users=tail_users)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--head-fraction", type=float, default=0.2)
    p.add_argument("--model", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.data = repo_path(args.data)
    args.out = repo_path(args.out)
    if not 0 < args.head_fraction < 1:
        p.error("--head-fraction must be between zero and one")
    models = []
    for spec in args.model:
        name, sep, path = spec.partition("=")
        if not sep or not name or not repo_path(path).is_file():
            p.error(f"Invalid model input: {spec}")
        models.append((name, repo_path(path)))
    if len({name for name, _ in models}) != len(models):
        p.error("Duplicate model names")
    results = []
    with duckdb.connect() as db:
        db.execute("SET threads=2")
        db.execute("SET memory_limit='3GB'")
        temp_path = REPO_ROOT / "outputs" / "bookrec_duckdb_tmp"
        temp_path.mkdir(parents=True, exist_ok=True)
        temp_dir = temp_path.as_posix()
        db.execute("SET temp_directory='" + temp_dir.replace("'", "''") + "'")
        print("Preparing shared evaluation data...", flush=True)
        sizes = prepare(db, args.data, args.split, args.head_fraction)
        print(f"Catalog={sizes[0]:,}, Head={sizes[1]:,}, Tail={sizes[0]-sizes[1]:,}, Users={sizes[2]:,}", flush=True)
        for name, path in models:
            print(f"Evaluating {name}...", flush=True)
            result = dict(model=name, split=args.split, head_fraction=args.head_fraction,
                          **evaluate(db, path, *sizes))
            results.append(result)
            print(result, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    tmp.replace(args.out)
    print(f"Saved: {args.out}", flush=True)


if __name__ == "__main__":
    main()
