#!/usr/bin/env python3
"""Validate Goodreads YA work-level Parquet outputs without loading rows in RAM.

Requires pyarrow. Exact train/validation/test (user_id, work_id) uniqueness
is checked using an on-disk SQLite primary key. Original Parquet files are
read-only. A validation_summary.json and validation_report.md are written.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path

import sqlite3
import sys
from typing import Any

SPLITS = ("train", "validation", "test")
FILES = ("book_work_mapping", "works", "interactions_work", *SPLITS)
REQUIRED = {
    "book_work_mapping": {"book_id", "work_id"},
    "works": {"work_id", "representative_book_id", "edition_count"},
    "interactions_work": {"user_id", "work_id", "rating", "rating_count"},
    **{s: {"user_id", "work_id", "rating", "rating_count", "is_positive",
           "edition_count", "source_row_count", "rating_min", "rating_max", "has_rating_conflict"} for s in SPLITS},
}


def parquet_module():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow가 필요합니다: python -m pip install pyarrow") from exc
    return pq


def read_batches(path: Path, columns: list[str], batch_size: int):
    pq = parquet_module()
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        yield batch.to_pydict()


def sqlite_store(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(str(path))
    db.execute("PRAGMA journal_mode=OFF")  # disposable local audit DB
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA cache_size=-65536")
    db.execute("CREATE TABLE observed (user_id TEXT NOT NULL, work_id TEXT NOT NULL, "
               "split TEXT NOT NULL, PRIMARY KEY(user_id,work_id)) WITHOUT ROWID")
    db.commit()
    return db


def count_truthy_rating(value: Any, count: Any) -> bool:
    return count is not None and count > 0 and value is not None and 1 <= value <= 5


def invalid_rating(value: Any, count: Any) -> bool:
    if value is None or count is None or count < 0:
        return True
    if count == 0:
        return value != 0
    return not count_truthy_rating(value, count)


def nonempty_id(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def save_report(out: Path, report: dict[str, Any]) -> None:
    path = out / "validation_summary.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Goodreads Young Adult — 전처리 파일 검증", "",
             f"- 결과: **{'PASS' if report['passed'] else 'FAIL'}**",
             f"- 생성: {report['generated_utc']}",
             f"- 데이터: `{report['data_dir']}`", "",
             "## 입력 파일 레코드 수", "",
             "| 파일 | 행 수 |", "| --- | ---: |"]
    lines.extend(f"| {name}.parquet | {n:,} |" for name, n in report["file_rows"].items())
    lines.extend(["", "## 검사", "",
                  "| 검사 | 위반 수 |", "| --- | ---: |"])
    lines.extend(f"| {name} | {num:,} |" for name, num in sorted(report["violations"].items()))
    lines.extend(["", "## 데이터 요약", "",
                  f"- Train 사용자: {report['users_train']:,}",
                  f"- Train 기준 미충족 사용자: {report['users_below_train_threshold']:,}",
                  f"- Train 관측 작품: {report['train_works_any_interaction']:,}",
                  f"- Train에서 명시적 평점을 받은 작품: {report['train_works_with_explicit_ratings']:,}",
                  f"- Validation/Test에 Positive가 없는 유지 사용자: {report['users_without_positive']['validation']:,} / {report['users_without_positive']['test']:,}",
                  "", "## 해석", "",
                  "- 전체 분할의 `(user_id, work_id)` 중복 여부를 SQLite로 정확히 확인합니다.",
                  "- Train에서 평점이 한 번 이상 있는 작품만 Warm-start 후보로 사용합니다.",
                  "- Positive가 없는 사용자는 해당 평가 지표의 사용자별 평균에서 제외하며 인원 수를 보고합니다."])
    if report["warnings"]:
        lines.extend(["", "## 경고", ""] + [f"- {x}" for x in report["warnings"]])
    (out / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    pq = parquet_module()
    data, out = args.data_dir.resolve(), args.out.resolve()
    if data == out:
        raise ValueError("출력 폴더는 입력 폴더와 달라야 합니다.")
    paths = {n: data / f"{n}.parquet" for n in FILES}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("필요한 파일이 없습니다:\n" + "\n".join(missing))
    out.mkdir(parents=True, exist_ok=True)
    file_rows: dict[str, int] = {}
    for name, path in paths.items():
        pf = pq.ParquetFile(path)
        cols = set(pf.schema_arrow.names)
        missing_cols = REQUIRED[name] - cols
        if missing_cols:
            raise ValueError(f"{path}: 필수 컬럼 누락: {sorted(missing_cols)}")
        file_rows[name] = pf.metadata.num_rows

    source_summary_path = data / "preprocessing_summary.json"
    source_summary = json.loads(source_summary_path.read_text(encoding="utf-8")) if source_summary_path.is_file() else {}
    settings = source_summary.get("settings", {})
    min_ratings = args.min_train_ratings if args.min_train_ratings is not None else int(settings.get("min_train_ratings", 10))
    min_positive = args.min_train_positives if args.min_train_positives is not None else int(settings.get("min_train_positives", 5))
    violations: Counter[str] = Counter()
    warnings: list[str] = []

    # Small metadata sets fit in memory; validate representative edition mapping.
    book_to_work: dict[str, str] = {}
    for b in read_batches(paths["book_work_mapping"], ["book_id", "work_id"], args.batch_size):
        for bid, wid in zip(b["book_id"], b["work_id"]):
            if not nonempty_id(bid) or not nonempty_id(wid):
                violations["mapping_invalid_ids"] += 1
                continue
            if bid in book_to_work:
                violations["mapping_duplicate_book_id"] += 1
                if book_to_work[bid] != wid:
                    violations["mapping_conflicting_book_work"] += 1
            else:
                book_to_work[bid] = wid
    works: dict[str, int] = {}
    for b in read_batches(paths["works"], ["work_id", "representative_book_id", "edition_count"], args.batch_size):
        for wid, bid, editions in zip(b["work_id"], b["representative_book_id"], b["edition_count"]):
            if not nonempty_id(wid):
                violations["works_invalid_id"] += 1
                continue
            if wid in works:
                violations["works_duplicate_work_id"] += 1
            if editions is None or editions < 1:
                violations["works_invalid_edition_count"] += 1
            works[wid] = editions
            if book_to_work.get(bid) != wid:
                violations["works_representative_mapping_mismatch"] += 1
    edition_counts = Counter(book_to_work.values())
    for wid, n in edition_counts.items():
        if wid not in works:
            violations["mapping_work_not_in_works"] += 1
        elif works[wid] != n:
            violations["works_edition_count_mismatch"] += 1
    for wid in works:
        if wid not in edition_counts:
            violations["works_without_mapping"] += 1

    # Exact per-(user,work) uniqueness check across all 3 files.
    dbpath = out / "_split_uniqueness.sqlite"
    if dbpath.exists():
        dbpath.unlink()
    db = sqlite_store(dbpath)
    train_rated = defaultdict(lambda: [0, 0])  # user -> rated count, positive count
    train_users: set[str] = set()
    train_works: set[str] = set()
    train_rated_works: set[str] = set()
    split_users: dict[str, set[str]] = {s: set() for s in SPLITS}
    positive_users: dict[str, set[str]] = {s: set() for s in ("validation", "test")}
    positives: Counter[str] = Counter()
    processed: Counter[str] = Counter()

    try:
        for name in SPLITS:
            print(f"[validate] {name}: inspecting records and checking pair uniqueness...", flush=True)
            required_cols = ["user_id", "work_id", "rating", "rating_count", "is_positive",
                             "edition_count", "source_row_count", "rating_min", "rating_max", "has_rating_conflict"]
            for b in read_batches(paths[name], required_cols, args.batch_size):
                keys: list[tuple[str, str, str]] = []
                for (uid, wid, rating, n_rated, pos, n_editions,
                     n_sources, rmin, rmax, conflict) in zip(*(b[k] for k in required_cols)):
                    processed[name] += 1
                    if not nonempty_id(uid) or not nonempty_id(wid):
                        violations[f"{name}_invalid_ids"] += 1
                        continue
                    if wid not in works:
                        violations[f"{name}_unknown_work"] += 1
                    if invalid_rating(rating, n_rated):
                        violations[f"{name}_invalid_rating"] += 1
                    if (n_editions is None or n_sources is None or n_editions < 1
                            or n_sources != n_editions or n_rated is None or n_rated > n_editions):
                        violations[f"{name}_invalid_edition_aggregation"] += 1
                    if n_rated is not None and n_rated > 0:
                        if (rmin is None or rmax is None or not (1 <= rmin <= rmax <= 5)
                                or rating is None or not (rmin <= rating <= rmax)):
                            violations[f"{name}_invalid_rating_bounds"] += 1
                        if conflict is None or bool(conflict) != (rmin != rmax):
                            violations[f"{name}_rating_conflict_flag_mismatch"] += 1
                    elif rmin is not None or rmax is not None or bool(conflict):
                        violations[f"{name}_unrated_bounds_nonempty"] += 1
                    expected_positive = rating is not None and rating >= 4.0 and n_rated is not None and n_rated > 0
                    if pos is None or bool(pos) != expected_positive:
                        violations[f"{name}_positive_flag_mismatch"] += 1
                    positives[name] += int(expected_positive)
                    split_users[name].add(uid)
                    if name == "train":
                        train_users.add(uid)
                        train_rated.setdefault(uid, [0, 0])
                        train_works.add(wid)
                        if n_rated is not None and n_rated > 0:
                            train_rated[uid][0] += 1
                            train_rated_works.add(wid)
                        train_rated[uid][1] += int(expected_positive)
                    elif expected_positive:
                        positive_users[name].add(uid)
                    keys.append((uid, wid, name))
                before = db.total_changes
                db.executemany("INSERT OR IGNORE INTO observed(user_id,work_id,split) VALUES(?,?,?)", keys)
                dup = len(keys) - (db.total_changes - before)
                if dup:
                    violations[f"{name}_duplicate_user_work_pairs"] += dup
                db.commit()
                if processed[name] % 1_000_000 < len(b["user_id"]):
                    print(f"[validate] {name}: {processed[name]:,} rows", flush=True)
        # Separate from duplicate counts: any eval user without a train profile?
        for name in ("validation", "test"):
            violations[f"{name}_user_missing_in_train"] = len(split_users[name] - train_users)
        insufficient = sum(rated < min_ratings or positive < min_positive
                           for rated, positive in train_rated.values())
        violations["train_users_below_threshold"] = insufficient

        # The complete prefilter works file has 34M rows; check count and
        # aggregates from file metadata and preprocess summary without materializing it.
        if source_summary:
            counts = source_summary.get("output_counts", {})
            expected = {"interactions_work": "work_rows", "train": "train_rows",
                        "validation": "validation_rows", "test": "test_rows"}
            for filename, key in expected.items():
                if key in counts and file_rows[filename] != counts[key]:
                    violations[f"summary_row_count_mismatch_{filename}"] += 1
            if "unique_works" in source_summary.get("books", {}) and len(works) != source_summary["books"]["unique_works"]:
                violations["summary_works_count_mismatch"] += 1
            for s in SPLITS:
                key = f"{s}_positive"
                if key in counts and positives[s] != counts[key]:
                    violations[f"summary_positive_count_mismatch_{s}"] += 1
            if "users_kept" in counts and len(train_users) != counts["users_kept"]:
                violations["summary_users_kept_mismatch"] += 1
        else:
            warnings.append("preprocessing_summary.json이 없어 원본 요약 통계와의 대조를 생략했습니다.")
        if not args.check_all_work_pairs:
            warnings.append("interactions_work.parquet의 전체 (user,work) 유일성 검사는 생략했습니다. 분할 파일 3개의 유일성은 정확히 검사했습니다.")
        else:
            print("[validate] checking exact uniqueness of all interactions_work...", flush=True)
            db.execute("DROP TABLE observed")
            db.execute("CREATE TABLE observed (user_id TEXT NOT NULL, work_id TEXT NOT NULL, "
                       "split TEXT NOT NULL, PRIMARY KEY(user_id,work_id)) WITHOUT ROWID")
            db.commit()
            all_count = 0
            for b in read_batches(paths["interactions_work"], ["user_id", "work_id"], args.batch_size):
                keys = []
                for uid, wid in zip(b["user_id"], b["work_id"]):
                    all_count += 1
                    if not nonempty_id(uid) or not nonempty_id(wid):
                        violations["all_work_invalid_id"] += 1
                        continue
                    if wid not in works:
                        violations["all_work_unknown_work"] += 1
                    keys.append((uid, wid, "all"))
                before = db.total_changes
                db.executemany("INSERT OR IGNORE INTO observed(user_id,work_id,split) VALUES(?,?,?)", keys)
                violations["all_work_duplicate_user_work_pairs"] += len(keys) - (db.total_changes - before)
                db.commit()
                if all_count % 1_000_000 < len(b["user_id"]):
                    print(f"[validate] interactions_work: {all_count:,}", flush=True)
    finally:
        db.close()
        if not args.keep_db:
            dbpath.unlink(missing_ok=True)

    users_without_positive = {s: len(train_users - positive_users[s]) for s in ("validation", "test")}
    if users_without_positive["validation"] or users_without_positive["test"]:
        warnings.append("일부 유지 사용자는 평가 split에 Positive가 없습니다. Recall/NDCG 분모에서 제외하고 수를 기록하세요.")
    # Treat all nonzero violations as failures. Record zero-valued core checks.
    for k in ["train_users_below_threshold", "validation_user_missing_in_train",
              "test_user_missing_in_train", "train_duplicate_user_work_pairs",
              "validation_duplicate_user_work_pairs", "test_duplicate_user_work_pairs"]:
        violations.setdefault(k, 0)
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data), "passed": not any(violations.values()),
        "file_rows": file_rows, "violations": dict(sorted(violations.items())),
        "settings": {"min_train_ratings": min_ratings, "min_train_positives": min_positive,
                     "all_work_pair_check": args.check_all_work_pairs},
        "users_train": len(train_users), "users_below_train_threshold": insufficient,
        "train_works_any_interaction": len(train_works),
        "train_works_with_explicit_ratings": len(train_rated_works),
        "positives": dict(positives),
        "users_without_positive": users_without_positive,
        "warnings": warnings,
    }
    save_report(out, report)
    return report


def main() -> int:
    p = argparse.ArgumentParser(description="Validate work-level Goodreads YA Parquet outputs (exact split-pair uniqueness)")
    p.add_argument("--data-dir", type=Path, default=Path("outputs/preprocess_full_v1_1_1"))
    p.add_argument("--out", type=Path, default=Path("outputs/validation_full_v1_1_1"))
    p.add_argument("--batch-size", type=int, default=50000)
    p.add_argument("--min-train-ratings", type=int, default=None)
    p.add_argument("--min-train-positives", type=int, default=None)
    p.add_argument("--check-all-work-pairs", action="store_true", help="Additional exact uniqueness audit of interactions_work.parquet")
    p.add_argument("--keep-db", action="store_true", help="Keep large temporary SQLite index in output directory")
    args = p.parse_args()
    if args.data_dir is not None:
        args.data_dir = repo_path(args.data_dir)
    if args.out is not None:
        args.out = repo_path(args.out)
    if args.batch_size <= 0:
        p.error("--batch-size must be positive")
    try:
        report = run(args)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    print(f"[done] {'PASS' if report['passed'] else 'FAIL'} — {args.out / 'validation_report.md'}")
    print(f"[done] train users={report['users_train']:,}, train-rated works={report['train_works_with_explicit_ratings']:,}")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
