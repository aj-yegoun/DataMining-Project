# 개인화 추천 알고리즘을 통한 도서 추천 편중 완화 가능성 분석

2026-2 데이터마이닝 Team Project. 인기 기반 추천과 개인화 추천을 비교하여 장서 노출 범위, 비인기 도서 노출, 추천 적합성을 평가한다. 실제 데이터는 도서관 대출 기록이 아닌 Goodreads 독서 및 평점 기록이다.

## Team Members

| 이름 | 학번 | 학과 |
|---|---|---|
| 이예고운 | 202422041 | 소프트웨어학과 |
| 윤아라 | 202422057 | 소프트웨어학과 |

Team Number: G09

## Overview

주요 알고리즘은 TF-IDF 및 저자 특징 기반 Content-based Filtering, 평점의 adjusted cosine 기반 Item-based Collaborative Filtering, 편향과 잠재요인을 학습하는 정규화 Matrix Factorization이다. Popularity는 Train에서 읽은 사용자 수를 사용하는 별도 Baseline이다.

작품 단위로 통합한 데이터를 사용자별 약 80:10:10으로 분할하며 Positive 평가 앵커를 보존한다. 전처리 및 MF seed는 42이다. Train 명시적 평점이 있는 34,187개 작품 전체를 후보로 사용하고 모든 Train 기록을 추천에서 제외한다. Catalog Coverage, Tail Coverage, Tail@10, Recall@10, NDCG@10, Tail Recall@10을 평가한다. Head는 Train 인기도 상위 20%이며 Tail Recall은 Tail 정답이 있는 사용자만 평균한다.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── CLEANUP_REPORT.md
├── data/README_about_data.md
├── scripts/
├── src/
│   ├── mf_config.json
│   ├── README_filtering.md
│   ├── README_MF.md
│   └── requirements_filtering.txt
└── results/
    ├── cbf/{validation,test}/
    ├── itemcf/{validation,test}/
    ├── mf/
    ├── popularity/
    └── comparison/
```

`data/raw/`, `data/processed/`, `outputs/`(중간 데이터 및 EDA 및 검증), `recsys_code/`(이전 구현 및 테스트), `temp/`(이전 분석 코드)는 로컬에 유지하고 기존 정책대로 Git에서 제외하였다 (저작권 및 데이터 크기 문제 등). CBF/ItemCF 전체 추천 CSV도 기존 ignore 규칙으로 제외된다. MF 가중치와 전체 추천은 저장소에 없으므로 직접 생성하거나 별도 공유받아야 한다.

## Data Access

[UCSD Goodreads Book Graph](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html)의 **Young Adult** 부분집합을 사용한다. 출처 페이지의 By Genre → Young Adult에서 다음 파일을 다운로드하여 `data/raw/`에 둔다.

- `goodreads_books_young_adult.json.gz` (사용 파일 105,051,116 bytes)
- `goodreads_interactions_young_adult.json.gz` (1,840,546,134 bytes)

리뷰 파일은 필요하지 않다. 제공자는 학술 용도만 허용하며 재배포 및 상업적 이용을 금지하므로 원본과 전처리 데이터를 Git에 포함하지 않는다. 공식 자료는 2017년 말 수집되었다. 팀의 다운로드 일자와 배포 버전은 확인되지 않았다. 로컬 전처리 기록은 `goodreads_young_adult_preprocessing_v1.1.1`, 생성일 2026-11-18(UTC)이다. 출처 페이지 확인일: 2026-12-04. 상세 통계는 [데이터 설명](data/README_about_data.md)을 참조한다.

## Environment Setup

Python 3.10 이상이 필요하다 (코드들은 Python 3.12.10 환경에서 실행되었었다). 터미널에서 `python`을 찾지 못하면 VS Code의 Python: Select Interpreter로 설치된 인터프리터를 선택하고 새 터미널을 연다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

NumPy, pandas, SciPy, scikit-learn, PyArrow, 테스트용 pytest는 기존 `src/requirements_filtering.txt`의 범위를 그대로 포함한다. MF의 기존 실험 명령에는 CUDA GPU와 CUDA 지원 PyTorch가 필요하다. `--device cpu`도 지원하나 GPU 결과와 수치 일치를 보장하지 않는다. 전처리 SQLite 및 Parquet 및 추천 파일에 수 GB 이상의 여유 디스크가 필요하다.

## Reproduction

명령은 저장소 루트 PowerShell 기준이며 CLI 상대 경로는 저장소 루트를 기준으로 해석한다. 재실행은 지정한 출력을 갱신하므로 보존할 파일이 있으면 `--out`/`--output-dir`을 별도 위치로 지정한다. 이번 정리에서는 전체 실험을 재실행하지 않았다.

### 1. 전처리 → 검증 → warm-start 준비

```powershell
New-Item -ItemType Directory -Force data/raw
python scripts/preprocess_v1_1_1.py --books data/raw/goodreads_books_young_adult.json.gz --interactions data/raw/goodreads_interactions_young_adult.json.gz --out outputs/preprocess_full_v1_1_1 --format parquet --seed 42 --min-train-ratings 10 --min-train-positives 5
python scripts/validate_preprocessed.py --data-dir outputs/preprocess_full_v1_1_1 --out outputs/validation_full_v1_1_1 --min-train-ratings 10 --min-train-positives 5
python scripts/prepare_warmstart.py --data-dir outputs/preprocess_full_v1_1_1 --out outputs/warmstart_full_v1_1_1 --validation-json outputs/validation_full_v1_1_1/validation_summary.json
New-Item -ItemType Directory -Force data/processed
Copy-Item outputs/preprocess_full_v1_1_1/train.parquet,outputs/preprocess_full_v1_1_1/works.parquet,outputs/preprocess_full_v1_1_1/book_work_mapping.parquet data/processed/
Copy-Item outputs/warmstart_full_v1_1_1/catalog.parquet,outputs/warmstart_full_v1_1_1/validation_truth.parquet,outputs/warmstart_full_v1_1_1/test_truth.parquet,outputs/warmstart_full_v1_1_1/validation_eval_users.parquet,outputs/warmstart_full_v1_1_1/test_eval_users.parquet data/processed/
```

판본별 명시적 평점은 사용자–작품별 평균으로 통합하고 0점은 미평가로 취급한다. Train 평점 10개 이상 및 Positive 5개 이상 사용자를 유지한다. Positive 앵커에 조건화한 분할이므로 단순 무작위 분할과 구별해야 한다.

### 2. Popularity, CBF, ItemCF

```powershell
python src/popularity.py --data data/processed --split validation --out results/popularity --head-fraction 0.2
python src/popularity.py --data data/processed --split test --out results/popularity --head-fraction 0.2
python src/content_based.py --split validation --output-dir results/cbf/validation
python src/content_based.py --split test --output-dir results/cbf/test
python src/item_based_cf.py --split validation --neighbors 50 --block-size 32 --bias-reg 25 --output-dir results/itemcf/validation
python src/item_based_cf.py --split test --neighbors 50 --block-size 32 --bias-reg 25 --output-dir results/itemcf/test
```

나머지는 기존 기본값(CBF author weight=0.5, max features=40,000; ItemCF min common=3, shrinkage=10)을 사용한다. 두 모델에는 학습 seed 옵션이 없다. [필터링 문서](src/README_filtering.md)에 기존 명령 등을 기록하였다. 

### 3. Matrix Factorization

최종 MF 설정은 CLI 기본값과 다르므로 아래 인자를 모두 지정한다. `mf_config.json`은 설정 기록용이며 자동 로드하지 않는다.

```powershell
python src/matrix_factorization.py --mode train --data data/processed --out results/mf --device cuda --seed 42 --factors 256 --lr 0.0005 --epochs 10 --save-epochs 10 --batch-size 8192 --reg 0.02 --reg-factors 0.02 --reg-item-factors 0.04 --reg-item-bias 2.0
python src/matrix_factorization.py --mode recommend --data data/processed --out results/mf --device cuda --checkpoint results/mf/mf_model.pt --split validation
python src/matrix_factorization.py --mode recommend --data data/processed --out results/mf --device cuda --checkpoint results/mf/mf_model.pt --split test
```

[MF 문서](src/README_MF.md)에 최종 설정과 기존 결과를 보존했다.

### 4. 공통 평가 및 비교표 생성

네 모델의 Test 추천을 생성한 뒤 실행한다. CSV와 Parquet 모두 지원한다. 기존 비교표를 보존하도록 예시는 별도 파일에 저장한다.

```powershell
python src/evaluate.py --data data/processed --split test --head-fraction 0.2 --model Popularity=results/popularity/popularity_test_top10.parquet --model CBF=results/cbf/test/cbf_test_top10.csv --model ItemCF=results/itemcf/test/itemcf_test_top10.csv --model MF=results/mf/mf_test_top10.parquet --out results/comparison/model_comparison_reproduced.csv
```

Validation 평가는 `--split validation`과 각 Validation 추천 경로를 사용한다. 평가기는 정확한 Top-10, 후보 및 사용자 집합, Train 중복 제외를 검증한다. 제출용 표는 [모델 비교 CSV](results/comparison/model_comparison.csv)이다. 최종 그림을 생성하는 추적된 코드는 현재 없다. 로컬 EDA 그림은 `outputs/eda_full/`에 있으며 제출 그림의 생성 코드는 추가 확인이 필요하다.
