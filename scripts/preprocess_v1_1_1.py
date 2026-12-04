#!/usr/bin/env python3
"""Goodreads Young Adult v1.1: edition-to-work aggregation + train-only filtering.

The original .json.gz files are never modified. SQLite is used for bounded-memory,
exact work-level aggregation. Output is Parquet (pyarrow) or .csv.gz.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
from html import unescape
from html.parser import HTMLParser
import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path

import random
import re
import sqlite3
import sys
import tempfile
from typing import Any, Iterable

BOOK_FIELDS = ["book_id", "work_id"]
WORK_FIELDS = ["work_id", "representative_book_id", "edition_count", "title",
               "author_ids_json", "author_tokens", "description", "language_code",
               "publication_year"]
INTERACTION_FIELDS = ["user_id", "work_id", "rating", "rating_count", "rating_min",
                      "rating_max", "has_rating_conflict", "has_unrated",
                      "edition_count", "source_row_count", "any_is_read"]
SPLIT_FIELDS = INTERACTION_FIELDS + ["is_positive"]
INT_FIELDS = {"edition_count", "source_row_count", "rating_count", "rating_min",
              "rating_max", "publication_year"}
FLOAT_FIELDS = {"rating"}
BOOL_FIELDS = {"has_rating_conflict", "has_unrated", "any_is_read", "is_positive"}


class HTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def normalize_text(raw: Any, strip_html: bool = False) -> str:
    if not isinstance(raw, str):
        return ""
    if strip_html:
        parser = HTMLText()
        try:
            parser.feed(raw)
            raw = " ".join(parser.parts)
        except (ValueError, AssertionError):
            raw = re.sub(r"<[^>]+>", " ", raw)
    return " ".join(unescape(raw).split())


def valid_id(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    return str(value).strip()


def parse_rating(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(number) or not number.is_integer():
        return None
    rating = int(number)
    return rating if 0 <= rating <= 5 else None


def to_year(value: Any) -> int | None:
    try:
        year = int(str(value))
        return year if 1000 <= year <= 2100 else None
    except (ValueError, TypeError):
        return None


def ids_from_authors(value: Any) -> list[str]:
    ids: list[str] = []
    if not isinstance(value, list):
        return ids
    for author in value:
        author_id = valid_id(author.get("author_id")) if isinstance(author, dict) else ""
        if author_id and author_id not in ids:
            ids.append(author_id)
    return ids


def iter_json_gz(path: Path, limit: int | None = None) -> Iterable[tuple[int, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if limit is not None and line_no > limit:
                break
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {e}") from e


def choose_representative(book: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """Prefer the most complete edition, then meaningful description length."""
    coverage = sum(bool(book[k]) for k in ("title", "description", "author_ids",
                                             "language_code", "publication_year"))
    return (coverage, bool(book["description"]), min(len(book["description"]), 20000),
            len(book["author_ids"]), len(book["title"]))


def read_books(path: Path) -> tuple[dict[str, str], dict[str, dict[str, Any]], Counter]:
    book_to_work: dict[str, str] = {}
    works: dict[str, dict[str, Any]] = {}
    stats = Counter()
    for line_no, row in iter_json_gz(path):
        stats["book_rows"] += 1
        if not isinstance(row, dict):
            stats["bad_book_rows"] += 1
            continue
        bid, wid = valid_id(row.get("book_id")), valid_id(row.get("work_id"))
        if not bid or not wid:
            stats["books_missing_id"] += 1
            continue
        if bid in book_to_work:
            stats["duplicate_book_rows"] += 1
            if book_to_work[bid] != wid:
                raise ValueError(f"Conflicting book_id → work_id for book_id={bid}")
            continue
        book_to_work[bid] = wid
        desc = normalize_text(row.get("description"), strip_html=True)
        authors = ids_from_authors(row.get("authors"))
        candidate = {
            "book_id": bid, "title": normalize_text(row.get("title")),
            "author_ids": authors, "description": desc,
            "language_code": normalize_text(row.get("language_code")),
            "publication_year": to_year(row.get("publication_year")),
        }
        quality = choose_representative(candidate)
        if wid not in works:
            works[wid] = {"representative": candidate, "score": quality, "edition_count": 0}
        work = works[wid]
        work["edition_count"] += 1
        old = work["representative"]
        if quality > work["score"] or (quality == work["score"] and bid < old["book_id"]):
            work["representative"] = candidate
            work["score"] = quality
    stats["unique_books"] = len(book_to_work)
    stats["unique_works"] = len(works)
    if not book_to_work:
        raise ValueError("No valid books found")
    return book_to_work, works, stats


class RowWriter:
    """Buffered, atomic per-file writer for Parquet or compressed CSV."""

    def __init__(self, path: Path, fields: list[str], fmt: str, batch_size: int) -> None:
        self.path = path
        self.partial = Path(str(path) + ".partial")
        self.fields, self.fmt, self.batch_size = fields, fmt, batch_size
        self.rows: list[dict[str, Any]] = []
        self.count = 0
        self.parquet = None
        self.file = None
        self.csv_writer = None
        if fmt == "parquet":
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq
            except ImportError as e:
                raise RuntimeError("Parquet needs pyarrow. Run: python -m pip install pyarrow") from e
            self.pa, self.pq = pa, pq
            self.schema = pa.schema([
                pa.field(name, pa.float64() if name in FLOAT_FIELDS else
                         pa.int64() if name in INT_FIELDS else
                         pa.bool_() if name in BOOL_FIELDS else pa.string())
                for name in fields
            ])
        else:
            self.file = gzip.open(self.partial, "wt", encoding="utf-8", newline="")
            self.csv_writer = csv.DictWriter(self.file, fieldnames=fields)
            self.csv_writer.writeheader()

    def append(self, row: dict[str, Any]) -> None:
        self.rows.append({key: row.get(key) for key in self.fields})
        if len(self.rows) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        if self.fmt == "parquet":
            table = self.pa.Table.from_pylist(self.rows, schema=self.schema)
            if self.parquet is None:
                self.parquet = self.pq.ParquetWriter(self.partial, self.schema,
                                                     compression="snappy")
            self.parquet.write_table(table)
        else:
            assert self.csv_writer is not None
            self.csv_writer.writerows(self.rows)
        self.count += len(self.rows)
        self.rows.clear()

    def close(self) -> None:
        self.flush()
        if self.parquet:
            self.parquet.close()
        elif self.fmt == "parquet":
            # Handle empty splits without losing the field schema.
            table = self.pa.Table.from_pylist([], schema=self.schema)
            self.pq.write_table(table, self.partial, compression="snappy")
        if self.file:
            self.file.close()
        self.partial.replace(self.path)

    def abort(self) -> None:
        if self.parquet:
            self.parquet.close()
        if self.file:
            self.file.close()
        self.partial.unlink(missing_ok=True)


def output_file(folder: Path, name: str, fmt: str) -> Path:
    return folder / (name + (".parquet" if fmt == "parquet" else ".csv.gz"))


def stable_seed(user_id: str, global_seed: int) -> int:
    h = hashlib.blake2b(f"{global_seed}\0{user_id}".encode("utf-8"), digest_size=8)
    return int.from_bytes(h.digest(), "big")


def split_user(rows: list[dict[str, Any]], seed: int, min_train_positives: int
               ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic per-user 80/10/10 split with positive eval anchors when feasible.

    The anchors are an evaluation-stratification policy, not a guarantee that
    all users will satisfy train-only filtering. Every work belongs to one split.
    """
    n = len(rows)
    if n < 3:
        return rows[:], [], []
    rng = random.Random(seed)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    n_val = max(1, int(n * 0.10 + 0.5))
    n_test = max(1, int(n * 0.10 + 0.5))
    if n_val + n_test >= n:
        n_val, n_test = 1, 1
    remaining = shuffled[:]
    val: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    positives = [r for r in remaining if r["rating"] >= 4.0]
    if len(positives) >= min_train_positives + 2:
        # Uniformly select independent positive anchors. Taking the *first*
        # two positive records from the shuffled array depletes the early
        # positions of positives and biases the subsequent test/val slices.
        test_anchor, val_anchor = rng.sample(positives, 2)
        test.append(test_anchor)
        val.append(val_anchor)
        reserved = {test_anchor["work_id"], val_anchor["work_id"]}
        remaining = [r for r in remaining if r["work_id"] not in reserved]
        # Crucial: re-randomize after reserving positive anchors.
        rng.shuffle(remaining)
    for bucket, target in ((test, n_test), (val, n_val)):
        count = target - len(bucket)
        bucket.extend(remaining[:count])
        remaining = remaining[count:]
    return remaining, val, test


def make_sqlite(connection_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(connection_path))
    conn.execute("PRAGMA journal_mode=OFF")  # Scratch DB; safe to rebuild on failure.
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("PRAGMA cache_size=-131072")  # 128 MiB cache.
    conn.execute("CREATE TABLE events (user_id TEXT NOT NULL, work_id TEXT NOT NULL, "
                 "book_id TEXT NOT NULL, rating INTEGER NOT NULL, is_read INTEGER NOT NULL)")
    return conn


def load_interactions(path: Path, book_to_work: dict[str, str], conn: sqlite3.Connection,
                      limit: int | None) -> Counter:
    stats = Counter()
    buf: list[tuple[str, str, str, int, int]] = []
    statement = "INSERT INTO events (user_id,work_id,book_id,rating,is_read) VALUES (?,?,?,?,?)"
    for line_no, row in iter_json_gz(path, limit=limit):
        stats["interaction_lines_scanned"] = line_no
        if not isinstance(row, dict):
            stats["bad_interaction_rows"] += 1
            continue
        uid, bid = valid_id(row.get("user_id")), valid_id(row.get("book_id"))
        if not uid or not bid:
            stats["missing_user_or_book_id"] += 1
            continue
        wid = book_to_work.get(bid)
        if wid is None:
            stats["unknown_book_id"] += 1
            continue
        rating = parse_rating(row.get("rating"))
        if rating is None:
            stats["invalid_rating"] += 1
            continue
        read = row.get("is_read")
        any_read = int(read is True or (isinstance(read, str) and read.lower() == "true"))
        buf.append((uid, wid, bid, rating, any_read))
        if rating == 0:
            stats["unrated_raw"] += 1
        else:
            stats["rated_raw"] += 1
        if len(buf) >= 20000:
            conn.executemany(statement, buf)
            stats["inserted"] += len(buf)
            buf.clear()
        if line_no % 1_000_000 == 0:
            print(f"[load] {line_no:,} interaction lines", flush=True)
    if buf:
        conn.executemany(statement, buf)
        stats["inserted"] += len(buf)
    conn.commit()
    return stats


AGGREGATE_QUERY = """
SELECT user_id,work_id,
       COUNT(*) AS source_row_count,
       COUNT(DISTINCT book_id) AS edition_count,
       SUM(CASE WHEN rating > 0 THEN rating ELSE 0 END) AS rating_sum,
       SUM(CASE WHEN rating > 0 THEN 1 ELSE 0 END) AS rating_count,
       MIN(CASE WHEN rating > 0 THEN rating END) AS rating_min,
       MAX(CASE WHEN rating > 0 THEN rating END) AS rating_max,
       MAX(CASE WHEN rating = 0 THEN 1 ELSE 0 END) AS has_unrated,
       MAX(is_read) AS any_is_read
FROM events GROUP BY user_id,work_id ORDER BY user_id,work_id
"""


def aggregated_row(sql_row: tuple[Any, ...]) -> dict[str, Any]:
    (uid, wid, source_count, edition_count, rating_sum, rating_count,
     rating_min, rating_max, has_unrated, any_is_read) = sql_row
    # The audit observed zero repeated user/book keys. Fail rather than averaging
    # duplicated copies of the same edition and biasing work ratings.
    if source_count != edition_count:
        raise ValueError(f"Repeated (user_id, book_id) for user={uid}, work={wid}; "
                         "run audit and resolve same-edition duplicates first")
    return {"user_id": uid, "work_id": wid,
            "rating": (rating_sum / rating_count if rating_count else 0.0),
            "rating_count": rating_count,
            "rating_min": rating_min, "rating_max": rating_max,
            "has_rating_conflict": bool(rating_count >= 2 and rating_min != rating_max),
            "has_unrated": bool(has_unrated), "edition_count": edition_count,
            "source_row_count": source_count, "any_is_read": bool(any_is_read)}


def write_metadata(book_to_work: dict[str, str], works: dict[str, dict[str, Any]],
                   writers: dict[str, RowWriter]) -> None:
    for bid in sorted(book_to_work):
        writers["book_work_mapping"].append({"book_id": bid, "work_id": book_to_work[bid]})
    for wid in sorted(works):
        info = works[wid]
        rep = info["representative"]
        writers["works"].append({
            "work_id": wid, "representative_book_id": rep["book_id"],
            "edition_count": info["edition_count"], "title": rep["title"],
            "author_ids_json": json.dumps(rep["author_ids"], ensure_ascii=False),
            "author_tokens": " ".join(f"author_{x}" for x in rep["author_ids"]),
            "description": rep["description"], "language_code": rep["language_code"],
            "publication_year": rep["publication_year"],
        })


def emit_user(rows: list[dict[str, Any]], writers: dict[str, RowWriter],
              stats: Counter, train_works: set[str], eval_item_counts: dict[str, Counter],
              eval_pos_counts: dict[str, Counter], *, seed: int,
              min_train_ratings: int, min_train_positives: int) -> None:
    if not rows:
        return
    stats["users_before_filter"] += 1
    for row in rows:
        writers["interactions_work"].append(row)
        stats["work_rows"] += 1
        stats["work_rated"] += int(row["rating_count"] > 0)
        stats["work_positive"] += int(row["rating"] >= 4.0)
        stats["work_conflict"] += int(row["has_rating_conflict"])
    train, val, test = split_user(rows, stable_seed(rows[0]["user_id"], seed),
                                  min_train_positives)
    train_rated = sum(row["rating_count"] > 0 for row in train)
    train_positive = sum(row["rating"] >= 4.0 for row in train)
    if train_rated < min_train_ratings or train_positive < min_train_positives:
        stats["users_removed_train_threshold"] += 1
        return
    stats["users_kept"] += 1
    for name, group in (("train", train), ("validation", val), ("test", test)):
        for row in group:
            enhanced = {**row, "is_positive": row["rating"] >= 4.0}
            writers[name].append(enhanced)
            stats[f"{name}_rows"] += 1
            stats[f"{name}_positive"] += int(enhanced["is_positive"])
            if name == "train":
                train_works.add(row["work_id"])
            else:
                eval_item_counts[name][row["work_id"]] += 1
                if enhanced["is_positive"]:
                    eval_pos_counts[name][row["work_id"]] += 1
    if not any(row["rating"] >= 4.0 for row in val):
        stats["users_without_val_positive"] += 1
    if not any(row["rating"] >= 4.0 for row in test):
        stats["users_without_test_positive"] += 1


def create_outputs(args: argparse.Namespace) -> tuple[dict[str, Any], Path]:
    books_path, interactions_path, outdir = args.books, args.interactions, args.out
    for input_path in (books_path, interactions_path):
        if not input_path.is_file():
            raise FileNotFoundError(f"Missing input: {input_path}")
    if args.format == "parquet":
        try:
            import pyarrow  # noqa: F401
        except ImportError as e:
            raise RuntimeError("Install Parquet dependency: python -m pip install pyarrow") from e
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"[input] books={books_path}; interactions={interactions_path}", flush=True)
    print("[books] Reading book IDs and choosing representative editions...", flush=True)
    book_to_work, works, book_stats = read_books(books_path)
    print(f"[books] {len(book_to_work):,} books -> {len(works):,} works", flush=True)

    writer_specs = {"book_work_mapping": BOOK_FIELDS, "works": WORK_FIELDS,
                    "interactions_work": INTERACTION_FIELDS,
                    "train": SPLIT_FIELDS, "validation": SPLIT_FIELDS, "test": SPLIT_FIELDS}
    writers: dict[str, RowWriter] = {}
    try:
        for name, fields in writer_specs.items():
            writers[name] = RowWriter(output_file(outdir, name, args.format), fields,
                                      args.format, args.batch_size)
        write_metadata(book_to_work, works, writers)
        scratch_parent = args.sqlite_dir or outdir
        scratch_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="goodreads_work_", dir=scratch_parent) as temp:
            conn = make_sqlite(Path(temp) / "staging.sqlite3")
            try:
                interaction_stats = load_interactions(interactions_path, book_to_work,
                                                      conn, args.max_interactions)
                print("[sqlite] Building covering user/work index (can take a while)...", flush=True)
                conn.execute("CREATE INDEX idx_uw ON events "
                             "(user_id,work_id,book_id,rating,is_read)")
                conn.commit()
                print("[aggregate] Grouping editions into (user_id, work_id) and splitting...",
                      flush=True)
                stats = Counter()
                train_works: set[str] = set()
                eval_item_counts = {"validation": Counter(), "test": Counter()}
                eval_pos_counts = {"validation": Counter(), "test": Counter()}
                cursor = conn.execute(AGGREGATE_QUERY)
                current_uid: str | None = None
                current_rows: list[dict[str, Any]] = []
                for sql_row in cursor:
                    row = aggregated_row(sql_row)
                    uid = row["user_id"]
                    if current_uid is not None and uid != current_uid:
                        emit_user(current_rows, writers, stats, train_works,
                                  eval_item_counts, eval_pos_counts, seed=args.seed,
                                  min_train_ratings=args.min_train_ratings,
                                  min_train_positives=args.min_train_positives)
                        current_rows = []
                    current_uid = uid
                    current_rows.append(row)
                    if stats["users_before_filter"] and stats["users_before_filter"] % 100_000 == 0 and not current_rows[:-1]:
                        if stats["users_before_filter"] != stats.get("users_last_reported", 0):
                            print(f"[aggregate] users processed={stats['users_before_filter']:,}, work pairs={stats['work_rows']:,}", flush=True)
                            stats["users_last_reported"] = stats["users_before_filter"]
                if current_rows:
                    emit_user(current_rows, writers, stats, train_works,
                              eval_item_counts, eval_pos_counts, seed=args.seed,
                              min_train_ratings=args.min_train_ratings,
                              min_train_positives=args.min_train_positives)
            finally:
                conn.close()
        for writer in writers.values():
            writer.close()
        report: dict[str, Any] = {
            "schema_version": "goodreads_young_adult_preprocessing_v1.1.1",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_url": "https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html",
            "partial_scan": args.max_interactions is not None,
            "input": {
                "books": str(books_path), "interactions": str(interactions_path),
                "book_size_bytes": books_path.stat().st_size,
                "interaction_size_bytes": interactions_path.stat().st_size,
            },
            "settings": {
                "format": args.format, "seed": args.seed,
                "split": "per-user approx 80/10/10 with evaluation-positive anchors",
                "min_train_ratings": args.min_train_ratings,
                "min_train_positives": args.min_train_positives,
                "rating_zero": "unrated; ignored in arithmetic mean",
                "rating_aggregation": "mean of available explicit edition ratings",
                "positive_definition": "aggregated rating >= 4.0",
                "max_interactions": args.max_interactions,
            },
            "books": dict(book_stats),
            "input_interactions": dict(interaction_stats),
            "output_counts": dict(stats),
            "files": {name: str(writer.path) for name, writer in writers.items()},
            "warm_start": {
                "train_works": len(train_works),
                "validation_cold_rows": sum(count for wid, count in eval_item_counts["validation"].items()
                                            if wid not in train_works),
                "test_cold_rows": sum(count for wid, count in eval_item_counts["test"].items()
                                      if wid not in train_works),
                "validation_cold_positive": sum(count for wid, count in eval_pos_counts["validation"].items()
                                                if wid not in train_works),
                "test_cold_positive": sum(count for wid, count in eval_pos_counts["test"].items()
                                          if wid not in train_works),
            },
        }
        summary_file = outdir / "preprocessing_summary.json"
        summary_file.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        report_md = outdir / "preprocessing_report.md"
        lines = ["# Goodreads Young Adult — preprocessing v1.1", "",
                 f"- Run: {'PARTIAL (development only)' if args.max_interactions is not None else 'FULL'}",
                 "- Unit: `work_id`; original files unchanged", "",
                 "## Key counts", "",
                 "| Measure | Count |", "| --- | ---: |",
                 f"| Books / works | {len(book_to_work):,} / {len(works):,} |",
                 f"| Valid source interactions | {interaction_stats['inserted']:,} |",
                 f"| Merged user–work interactions (all users) | {stats['work_rows']:,} |",
                 f"| Extra edition records merged | {interaction_stats['inserted'] - stats['work_rows']:,} |",
                 f"| Conflicting user–work ratings | {stats['work_conflict']:,} |",
                 f"| Users before / after train-only threshold | {stats['users_before_filter']:,} / {stats['users_kept']:,} |",
                 f"| Train / validation / test rows | {stats['train_rows']:,} / {stats['validation_rows']:,} / {stats['test_rows']:,} |",
                 f"| Train / validation / test positives | {stats['train_positive']:,} / {stats['validation_positive']:,} / {stats['test_positive']:,} |",
                 "", "## Evaluation cautions", "",
                 "- Split is performed on the aggregated user/work key before train-only eligibility filtering.",
                 "- Every user/work pair is assigned to exactly one split; do not randomly split editions.",
                 "- `rating=0` means unrated, not negative or an observed 0-star rating.",
                 "- The outputs include non-positive and unrated records; models should define their learning signal explicitly.",
                 "- Warm-start vs cold-start is indicated by the summary counts, not removed from validation/test.",
                 "- Per-user stratification reserves a positive in each evaluation split when feasible; document this protocol.",
                 "- Positive threshold is applied after averaging edition ratings.",
                 "", "## Output artifacts", ""]
        lines.extend(f"- `{path.name}`: {name}" for name, path in ((n, w.path) for n, w in writers.items()))
        report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return report, outdir
    except BaseException:
        for writer in writers.values():
            try:
                writer.abort()
            except Exception:
                pass
        raise


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Goodreads Young Adult work-level preprocessing v1.1")
    p.add_argument("--books", type=Path, default=Path("data/raw/goodreads_books_young_adult.json.gz"))
    p.add_argument("--interactions", type=Path, default=Path("data/raw/goodreads_interactions_young_adult.json.gz"))
    p.add_argument("--out", type=Path, default=Path("outputs/preprocessed_v1_1"))
    p.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    p.add_argument("--max-interactions", type=int, default=None,
                   help="Process only the first N interaction rows (quick smoke test; biased prefix)")
    p.add_argument("--min-train-ratings", type=int, default=10)
    p.add_argument("--min-train-positives", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=20000)
    p.add_argument("--sqlite-dir", type=Path, default=None,
                   help="Directory for temporary SQLite database; needs several GB free")
    args = p.parse_args()
    if args.books is not None:
        args.books = repo_path(args.books)
    if args.interactions is not None:
        args.interactions = repo_path(args.interactions)
    if args.out is not None:
        args.out = repo_path(args.out)
    if args.sqlite_dir is not None:
        args.sqlite_dir = repo_path(args.sqlite_dir)
    if args.max_interactions is not None and args.max_interactions < 1:
        p.error("--max-interactions must be >= 1")
    if args.min_train_ratings < 0 or args.min_train_positives < 0:
        p.error("train thresholds must be >= 0")
    if args.batch_size < 1:
        p.error("batch-size must be >= 1")
    return args


def main() -> None:
    args = parse_args()
    report, out = create_outputs(args)
    print(f"[done] output={out.resolve()}")
    print(f"[done] works={report['books']['unique_works']:,}; "
          f"work_pairs={report['output_counts'].get('work_rows', 0):,}; "
          f"kept_users={report['output_counts'].get('users_kept', 0):,}")
    if report["partial_scan"]:
        print("[warning] Prefix scan only; not representative of the full dataset")


if __name__ == "__main__":
    try:
        main()
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        sys.exit(1)
