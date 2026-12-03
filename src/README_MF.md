# Matrix Factorization (MF)

## 모델 설명
명시적 평점을 이용한 Regularized Latent-Factor Matrix Factorization이다.
전체 평균 평점, 사용자 편향, 도서 편향, 사용자와 도서 잠재요인의 내적을 합하여 예측 평점을 계산한다.
평점 예측 MSE와 사용자·도서 잠재요인 및 편향에 대한 개별 L2 정규화 항을 사용한다.
별도의 re-ranking이나 인기도 페널티는 적용하지 않았다.

## 최종 설정
| Parameter | Value |
|---|---:|
| Latent factors | 256 |
| Learning rate | 0.0005 |
| Epochs | 10 |
| Batch size | 8192 |
| User factor regularization | 0.02 |
| Item factor regularization | 0.04 |
| User bias regularization | 0.02 |
| Item bias regularization | 2.0 |
| Optimizer | SparseAdam |
| Seed | 42 |
| Top-K | 10 |

## 실행 방법
Python, PyTorch, NumPy, DuckDB, PyArrow가 필요하다. GPU 사용을 권장한다.
프로젝트 루트에서 실행하며 전처리 데이터는 data/processed에 둔다.

### 학습
```bash
python src/matrix_factorization.py --mode train --data data/processed --out results/mf --device cuda --seed 42 --factors 256 --lr 0.0005 --epochs 10 --save-epochs 10 --batch-size 8192 --reg 0.02 --reg-factors 0.02 --reg-item-factors 0.04 --reg-item-bias 2.0
```
출력: results/mf/mf_model.pt

### Test 추천
```bash
python src/matrix_factorization.py --mode recommend --data data/processed --out results/mf --device cuda --checkpoint results/mf/mf_model.pt --split test
```
출력: results/mf/mf_test_top10.parquet. Validation은 --split validation으로 변경한다.

### 공통 평가
```bash
python src/evaluate.py --data data/processed --split test --head-fraction 0.2 --model MF=results/mf/mf_test_top10.parquet --out results/mf/mf_test_metrics.csv
```

## Test 평가 조건
- 평가 사용자 222,369명, 후보 도서 34,187종, 사용자별 Top-10 추천
- Head 6,838종, Tail 27,349종 (학습 데이터 읽은 사람 수 기준 상위 20%를 Head로 정의)
- 전체 추천 2,223,690건
- 정답은 Test 평점 4점 이상이며 학습 데이터에 존재하는 사용자-도서 기록은 추천에서 제외한다.

## Test 결과
| Metric | Value |
|---|---:|
| catalog_coverage | 0.463393 |
| tail_coverage | 0.352883 |
| tail_at_10 | 0.388744 |
| recall_at_10 | 0.097677 |
| ndcg_at_10 | 0.081152 |
| tail_recall_at_10 | 0.009649 |

## 결과 파일
- results/mf_test_metrics.csv: 최종 MF Test 평가
- results/mf_validation_metrics.csv: 최종 MF Validation 평가 (seed 42)
- results/model_comparison.csv: 네 알고리즘 비교

학습된 가중치와 전체 추천 결과는 별도로 공유한다.
비교표의 ItemCF는 팀원에게 전달받은 추천 결과에 대한 평가이며 구현 수정 여부는 확인되지 않았다.
