# Popularity Baseline 검증 결과

학습 데이터에서 읽은 사람이 많은 작품 순으로 정렬하고, 사용자별 학습 기록에 있는 작품을 제외해 10권씩 추천했다.

## 실험 규모

| Field | Value |
|---|---:|
| `users` | 222,418 |
| `recommendation_rows` | 2,224,180 |
| `catalog_size` | 34,187 |
| `head_size` | 6,838 |
| `tail_size` | 27,349 |
| `recommended_works` | 76 |
| `tail_eval_users` | 33,397 |

## 평가 지표

| Metric | Value |
|---|---:|
| `catalog_coverage` | 0.2223% |
| `tail_coverage` | 0% |
| `tail_at_10` | 0% |
| `recall_at_10` | 0.2025 |
| `ndcg_at_10` | 0.1704 |
| `tail_recall_at_10` | 0% |

이번 검증에서는 인기도 상위 20%인 6,838종을 Head로, 나머지 27,349종을 Tail로 분류했다. Tail Recall@10은 Tail 정답 작품이 있는 사용자 33,397명을 대상으로 계산했다.

## 결과 해석

사용자가 검증 데이터에서 높게 평가한 작품 중 평균 20.25%가 추천 10권에 포함됐다. 전체 후보 34,187종 중 실제로 추천된 작품은 76종(0.2223%)이었다. 추천된 작품이 모두 Head에 속해 Tail 작품은 한 번도 노출되지 않았다.
