"""Goodreads YA popularity baseline. Install duckdb with pip before running."""
import argparse
import csv
import math
from pathlib import Path
from common import repo_path, RESULTS_DIR
from tempfile import TemporaryDirectory

import duckdb


def run(data, output, split, head_fraction):
    if not 0 < head_fraction < 1:
        raise ValueError("head fraction must be between zero and one")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp, duckdb.connect() as db:
        db.execute("SET threads=4")
        for name, filename in (("train", "train"), ("catalog", "catalog"),
                               ("users", f"{split}_eval_users"), ("truth", f"{split}_truth")):
            paths = list(data.rglob(filename + ".parquet"))
            if len(paths) != 1:
                raise ValueError(f"Expected one {filename}.parquet under {data}, found {len(paths)}")
            db.read_parquet(str(paths[0])).create_view(name)
        # Preprocessing guarantees one row per (user_id, work_id).
        db.execute("""
            CREATE TEMP TABLE ranked AS
            WITH counts AS (
                SELECT work_id, count(*) AS readers FROM train
                WHERE any_is_read GROUP BY work_id
            )
            SELECT work_id, row_number() OVER (
                ORDER BY coalesce(readers, 0) DESC, work_id ASC
            ) AS pos FROM catalog LEFT JOIN counts USING (work_id)
        """)
        catalog_size = db.execute("SELECT count(*) FROM ranked").fetchall()[0][0]
        head_size = math.ceil(catalog_size * head_fraction)
        db.execute("CREATE TEMP TABLE remaining AS SELECT user_id FROM users")
        db.execute("CREATE TEMP TABLE recs(user_id VARCHAR, work_id VARCHAR, rank INTEGER)")
        # A user with ten unseen works in this prefix already has the exact full-catalog top ten.
        limit = min(32, catalog_size)
        while db.execute("SELECT EXISTS (SELECT 1 FROM remaining)").fetchall()[0][0]:
            db.execute("""
                CREATE OR REPLACE TEMP TABLE picked AS
                SELECT u.user_id, b.work_id,
                       row_number() OVER (PARTITION BY u.user_id ORDER BY b.pos) AS rank
                FROM remaining u CROSS JOIN (SELECT * FROM ranked WHERE pos <= ?) b
                ANTI JOIN (SELECT user_id, work_id FROM train
                           SEMI JOIN (SELECT work_id FROM ranked WHERE pos <= ?) USING (work_id)) s
                  ON s.user_id = u.user_id AND s.work_id = b.work_id
                QUALIFY rank <= 10
            """, [limit, limit])
            db.execute("CREATE OR REPLACE TEMP TABLE done AS SELECT user_id FROM picked WHERE rank=10")
            db.execute("INSERT INTO recs SELECT p.* FROM picked p SEMI JOIN done USING (user_id)")
            db.execute("DELETE FROM remaining USING done WHERE remaining.user_id=done.user_id")
            if limit == catalog_size:
                if db.execute("SELECT count(*) FROM remaining").fetchall()[0][0]:
                    raise ValueError("Some evaluation users have fewer than ten unseen candidates")
                break
            limit = min(limit * 2, catalog_size)

        result = db.execute("""
            WITH labels AS (
                SELECT user_id, count(*) AS n, count_if(pos > ?) AS nt
                FROM truth JOIN ranked USING (work_id) GROUP BY user_id
            ), hits AS (
                SELECT r.user_id, count(t.work_id) AS h,
                       count(t.work_id) FILTER (WHERE pos > ?) AS ht,
                       sum(CASE WHEN t.work_id IS NOT NULL THEN 1/log2(1+rank) ELSE 0 END) AS dcg
                FROM recs r JOIN ranked USING (work_id)
                LEFT JOIN truth t USING (user_id, work_id) GROUP BY r.user_id
            ), ideals AS (
                SELECT i, sum(1/log2(1+i)) OVER (ORDER BY i) AS idcg FROM range(1,11) k(i)
            ), exposure AS (
                SELECT count(*) AS rows, count(DISTINCT work_id) AS works,
                       count(DISTINCT work_id) FILTER (WHERE pos > ?) AS tails,
                       avg((pos > ?)::INT) AS tail_at_10 FROM recs JOIN ranked USING (work_id)
            )
            SELECT count(*) AS users, (SELECT rows FROM exposure) AS recommendation_rows,
                   ? AS catalog_size, ? AS head_size, ? AS tail_size,
                   (SELECT works FROM exposure) AS recommended_works,
                   (SELECT works FROM exposure)/? AS catalog_coverage,
                   (SELECT tails FROM exposure)/? AS tail_coverage,
                   (SELECT tail_at_10 FROM exposure) AS tail_at_10,
                   avg(h/n) AS recall_at_10, avg(dcg/idcg) AS ndcg_at_10,
                   avg(ht/nullif(nt,0)) AS tail_recall_at_10, count_if(nt>0) AS tail_eval_users
            FROM hits JOIN labels USING (user_id) JOIN ideals ON i=least(n,10)
        """, [head_size]*4 + [catalog_size, head_size, catalog_size-head_size,
                               catalog_size, catalog_size-head_size])
        metrics = dict(zip([col[0] for col in result.description], result.fetchall()[0]))
        expected = db.execute("SELECT count(*) FROM users").fetchall()[0][0]
        if metrics["users"] != expected or metrics["recommendation_rows"] != 10 * expected:
            raise ValueError("Evaluation population or recommendation count mismatch")
        filename = f"popularity_{split}"
        recommendations = Path(tmp) / (filename + "_top10.parquet")
        db.sql("SELECT * FROM recs ORDER BY user_id, rank").write_parquet(str(recommendations))
        summary = Path(tmp) / (filename + "_metrics.csv")
        with summary.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=metrics)
            writer.writeheader()
            writer.writerow(metrics)
        for artifact in (recommendations, summary):
            artifact.replace(output / artifact.name)
        print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Root containing the processed files")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "popularity")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--head-fraction", type=float, default=0.2)
    args = parser.parse_args()
    args.data = repo_path(args.data)
    args.out = repo_path(args.out)
    run(args.data, args.out, args.split, args.head_fraction)
