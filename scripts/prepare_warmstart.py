#!/usr/bin/env python3
"""Prepare a common full-catalog warm-start evaluation protocol for Goodreads YA.

Warm item: any work_id with >=1 explicit (1..5) training rating.
Ground truth: validation/test work_id with aggregated rating >=4.
Seen set: all train user/work interactions, INCLUDING rating=0; models must filter.

Does not modify source files. Uses streaming PyArrow reads and writes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path

import sys
from typing import Any


def arrow_modules():
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow가 필요합니다: python -m pip install pyarrow") from exc
    return pa, pc, pq


class AtomicParquetWriter:
    def __init__(self, path: Path, schema: Any):
        _, _, pq = arrow_modules()
        self.path = path
        self.partial = path.with_name(path.name + ".partial")
        if self.partial.exists():
            self.partial.unlink()
        self.writer = pq.ParquetWriter(self.partial, schema, compression="snappy")
        self.rows = 0

    def write(self, table: Any) -> None:
        if table.num_rows:
            self.writer.write_table(table)
            self.rows += table.num_rows

    def close(self) -> None:
        self.writer.close()
        self.partial.replace(self.path)

    def abort(self) -> None:
        self.writer.close()
        self.partial.unlink(missing_ok=True)


def check_validation_report(path: Path | None, data: Path, pfiles: dict[str, Path]) -> dict | None:
    if path is None:
        print("[warning] Validation report not provided. Run validate_preprocessed.py first.", flush=True)
        return None
    if not path.is_file():
        raise FileNotFoundError(f"검증 결과 파일이 없습니다: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report.get("passed"):
        raise ValueError("검증 결과가 FAIL입니다. 먼저 입력 파일 문제를 해결하세요.")
    if Path(report.get("data_dir", "")).resolve() != data:
        raise ValueError("검증 보고서의 입력 경로가 현재 --data-dir과 다릅니다.")
    _, _, pq = arrow_modules()
    for name in ("train", "validation", "test"):
        n = pq.ParquetFile(pfiles[name]).metadata.num_rows
        if report.get("file_rows", {}).get(name) != n:
            raise ValueError(f"검증 이후 {name}.parquet 행 수가 변경됐습니다.")
    return report


def count_train_work_stats(train_path: Path, batch_size: int, all_users: set[str]) -> tuple[dict[str, list[int]], int, int]:
    _, _, pq = arrow_modules()
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    rated_total = 0
    train_total = 0
    pf = pq.ParquetFile(train_path)
    expected = {"user_id", "work_id", "rating_count", "is_positive"}
    if not expected.issubset(pf.schema_arrow.names):
        raise ValueError(f"train.parquet 필수 컬럼 누락: {sorted(expected-set(pf.schema_arrow.names))}")
    print("[warmstart] Building catalog from explicit Train ratings...", flush=True)
    for batch in pf.iter_batches(batch_size=batch_size,
                                 columns=["user_id", "work_id", "rating_count", "is_positive"]):
        b = batch.to_pydict()
        for uid, wid, n, pos in zip(b["user_id"], b["work_id"], b["rating_count"], b["is_positive"]):
            if not isinstance(uid, str) or not uid or not isinstance(wid, str) or not wid:
                raise ValueError("Train에서 빈 ID 발견. 먼저 validate_preprocessed.py를 실행하세요.")
            all_users.add(uid)
            item = stats[wid]
            item[0] += 1  # all train interactions, including unrated
            if n is not None and n > 0:
                item[1] += 1
                rated_total += 1
                if pos:
                    item[2] += 1
            train_total += 1
        if train_total % 1_000_000 < batch.num_rows:
            print(f"[warmstart] train: {train_total:,} rows", flush=True)
    return stats, rated_total, train_total


def emit_catalog(path: Path, work_stats: dict[str, list[int]]) -> set[str]:
    pa, _, pq = arrow_modules()
    schema = pa.schema([
        ("work_id", pa.string()),
        ("n_train_interactions", pa.int64()),
        ("n_train_explicit_ratings", pa.int64()),
        ("n_train_positive", pa.int64()),
    ])
    rows = [{"work_id": wid,
             "n_train_interactions": v[0], "n_train_explicit_ratings": v[1],
             "n_train_positive": v[2]} for wid, v in sorted(work_stats.items()) if v[1] > 0]
    tbl = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(tbl, path, compression="snappy")
    return {r["work_id"] for r in rows}


def prepare_eval(name: str, src: Path, out: Path, allowed: set[str], batch_size: int) -> dict[str, Any]:
    pa, pc, pq = arrow_modules()
    pf = pq.ParquetFile(src)
    required = {"user_id", "work_id", "rating", "is_positive"}
    if not required.issubset(pf.schema_arrow.names):
        raise ValueError(f"{src}: 필수 컬럼 누락 {sorted(required-set(pf.schema_arrow.names))}")
    allowed_arrow = pa.array(sorted(allowed), type=pa.string())
    schema = pf.schema_arrow
    truth_schema = pa.schema([schema.field("user_id"), schema.field("work_id"), schema.field("rating")])
    warm_writer = AtomicParquetWriter(out / f"{name}_warm.parquet", schema)
    truth_writer = AtomicParquetWriter(out / f"{name}_truth.parquet", truth_schema)
    positives_users: set[str] = set()
    counts = {"source_rows": 0, "warm_rows": 0, "truth_positives": 0,
              "cold_rows_excluded": 0, "cold_positive_excluded": 0}
    try:
        for batch in pf.iter_batches(batch_size=batch_size):
            table = pa.Table.from_batches([batch], schema=schema)
            warm_mask = pc.fill_null(pc.is_in(table["work_id"], value_set=allowed_arrow), False)
            positive_mask = pc.fill_null(table["is_positive"], False)
            cold_mask = pc.invert(warm_mask)
            n_cold = int(pc.sum(pc.cast(cold_mask, pa.int64())).as_py() or 0)
            n_cold_pos = int(pc.sum(pc.cast(pc.and_(cold_mask, positive_mask), pa.int64())).as_py() or 0)
            warm = table.filter(warm_mask)
            truth = warm.filter(pc.fill_null(warm["is_positive"], False)).select(["user_id", "work_id", "rating"])
            warm_writer.write(warm)
            truth_writer.write(truth)
            positives_users.update(truth["user_id"].to_pylist())
            counts["source_rows"] += table.num_rows
            counts["warm_rows"] += warm.num_rows
            counts["truth_positives"] += truth.num_rows
            counts["cold_rows_excluded"] += n_cold
            counts["cold_positive_excluded"] += n_cold_pos
            if counts["source_rows"] % 1_000_000 < table.num_rows:
                print(f"[warmstart] {name}: {counts['source_rows']:,} rows", flush=True)
        warm_writer.close()
        truth_writer.close()
    except Exception:
        warm_writer.abort()
        truth_writer.abort()
        raise
    user_table = pa.table({"user_id": pa.array(sorted(positives_users), type=pa.string())})
    pq.write_table(user_table, out / f"{name}_eval_users.parquet", compression="snappy")
    counts["eligible_users"] = len(positives_users)
    return counts


def save_report(out: Path, obj: dict[str, Any]) -> None:
    (out / "warmstart_summary.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# Goodreads Young Adult — Warm-start 평가 데이터", "",
             f"- 생성: {obj['generated_utc']}",
             f"- 입력: `{obj['data_dir']}`", "",
             "## Warm-start 정의", "",
             "- **후보 작품:** Train에서 명시적 평점(1~5)을 받은 이력이 1건 이상 있는 `work_id`.",
             "- **평가 정답:** Validation/Test의 통합 평점 4 이상인 Warm-start 작품.",
             "- **추천 시 반드시 제외:** 해당 사용자가 Train에서 이미 상호작용한 모든 작품(미평가 포함). 이 스크립트는 원본 Train을 수정하지 않음.",
             "- **후보 방식:** 매 사용자에게 동일한 전체 Warm-start 카탈로그에서 Train에 이미 등장한 작품만 제외. Negative sampling 없음.",
             "- **평균 지표 분모:** 해당 split에 Warm-start Positive 정답이 1개 이상 있는 사용자만 포함. 제외 인원은 보고함.",
             "", "## 결과", "",
             f"- Train 사용자: {obj['train_users']:,}",
             f"- Train 등장 작품: {obj['train_works_any_interaction']:,}",
             f"- Train 명시적 평점 작품 (=후보): {obj['catalog_works']:,}",
             f"- Train 유효 평점 기록: {obj['train_explicit_ratings']:,}", "",
             "| 항목 | Validation | Test |", "| --- | ---: | ---: |"]
    for label, key in [("원본 행", "source_rows"), ("Warm 행", "warm_rows"),
                       ("제외된 Cold 행", "cold_rows_excluded"),
                       ("제외된 Cold Positive", "cold_positive_excluded"),
                       ("Warm Positive 정답", "truth_positives"),
                       ("평가 사용자", "eligible_users"),
                       ("Positive 정답 없는 유지 사용자", "users_without_warm_positive")]:
        lines.append(f"| {label} | {obj['evaluation']['validation'][key]:,} | {obj['evaluation']['test'][key]:,} |")
    lines.extend(["", "## 생성 파일", "",
                  "- `catalog.parquet`: Train 명시적 평점에 기반한 Warm-start 작품 목록과 인기도 통계",
                  "- `validation_warm.parquet`, `test_warm.parquet`: 후보 작품으로 필터된 평가 레코드(미평가·Non-positive 포함)",
                  "- `validation_truth.parquet`, `test_truth.parquet`: Warm-start Positive 정답",
                  "- `validation_eval_users.parquet`, `test_eval_users.parquet`: 지표 분모에 포함될 사용자 ID",
                  "- 학습 입력은 원본 `train.parquet`를 사용. 명시적 평점 여부는 `rating_count > 0`으로 판단.",
                  "", "**주의:** 원본 분할은 Positive 앵커를 사용하는 평가용 층화 규칙입니다. 모델별로 평가 대상·후보·정답을 바꾸지 마세요."])
    (out / "warmstart_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    _, _, pq = arrow_modules()
    data = args.data_dir.resolve()
    out = args.out.resolve()
    if data == out:
        raise ValueError("출력 폴더는 입력 폴더와 달라야 합니다.")
    paths = {n: data / f"{n}.parquet" for n in ("train", "validation", "test")}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"파일이 없습니다: {path}")
    out.mkdir(parents=True, exist_ok=True)
    check_validation_report(args.validation_json, data, paths)

    train_users: set[str] = set()
    work_stats, rated, train_rows = count_train_work_stats(paths["train"], args.batch_size, train_users)
    allowed = emit_catalog(out / "catalog.parquet", work_stats)
    print(f"[warmstart] Candidate catalog: {len(allowed):,} train-rated works", flush=True)
    evaluation = {}
    for name in ("validation", "test"):
        evaluation[name] = prepare_eval(name, paths[name], out, allowed, args.batch_size)
        evaluation[name]["users_without_warm_positive"] = len(train_users) - evaluation[name]["eligible_users"]
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data),
        "protocol": {"warm_item": "work_id with >=1 explicit (1..5) Train rating",
                     "positive": "aggregated rating >= 4", "seen_exclusion": "all Train interactions, including rating=0",
                     "candidate_sampling": "none; full warm-start catalog", "no_positive_user_metric": "exclude from per-user Recall/NDCG mean"},
        "train_users": len(train_users), "train_interactions": train_rows,
        "train_explicit_ratings": rated,
        "train_works_any_interaction": len(work_stats), "catalog_works": len(allowed),
        "evaluation": evaluation,
        "files": {x: str(out / f"{x}.parquet") for x in (
            "catalog", "validation_warm", "test_warm", "validation_truth", "test_truth",
            "validation_eval_users", "test_eval_users")}
    }
    save_report(out, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Goodreads YA full-catalog warm-start evaluation files")
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/preprocess_full_v1_1_1"))
    parser.add_argument("--out", type=Path, default=Path("outputs/warmstart_full_v1_1_1"))
    parser.add_argument("--validation-json", type=Path, default=None,
                        help="Use a PASS validation_summary.json produced by validate_preprocessed.py")
    parser.add_argument("--batch-size", type=int, default=50000)
    args = parser.parse_args()
    if args.data_dir is not None:
        args.data_dir = repo_path(args.data_dir)
    if args.out is not None:
        args.out = repo_path(args.out)
    if args.validation_json is not None:
        args.validation_json = repo_path(args.validation_json)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        report = run(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    print(f"[done] {args.out / 'warmstart_report.md'}")
    print(f"[done] warm catalog={report['catalog_works']:,}; validation/test positives="
          f"{report['evaluation']['validation']['truth_positives']:,}/"
          f"{report['evaluation']['test']['truth_positives']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
