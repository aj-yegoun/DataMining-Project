# Dataset

이번 데이터마이닝 프로젝트에서는 **UCSD Goodreads Dataset의 Young Adult 장르 데이터**를 사용하였습니다. 

전체 데이터셋의 규모와 실험 환경을 고려하여, 상대적으로 적은 도서 수와 충분한 사용자 상호작용을 가진 Young Adult 장르를 선정하였습니다.

## 1. Data Source

- Dataset: UCSD Goodreads - Young Adult
- 도서 수: 93,398권
- 사용자 수: 644,686명
- 상호작용 수: 34,919,254건

사용한 데이터 파일은 다음과 같습니다.

- `goodreads_books_young_adult.json.gz`
- `goodreads_interactions_young_adult.json.gz`

데이터 이용 및 재배포 조건을 고려하여, 원본 데이터와 전처리된 데이터는 repository에 포함하지 않았습니다.

원본 데이터는 아래 링크에서 직접 다운로드할 수 있습니다.

https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html

전처리 규칙은 하단에 후술하였습니다.

## 2. Preprocessing

Content-based Filtering, Item-based Collaborative Filtering, Latent Factor Model을 동일한 조건에서 비교하기 위해 다음과 같은 전처리 기준을 적용합니다.

- `user_id`, `book_id`, `work_id`의 유효성 및 매핑 관계 검사
- 동일 작품의 여러 판본(`book_id`)을 작품(`work_id`) 단위로 통합
- 동일 사용자–작품 간 복수 평점은 산술평균으로 통합
- `rating=0`은 미평가(Unrated)로 처리하며, 평균 평점 계산에서 제외
- 통합 평점 4.0 이상을 Positive로 정의
- Train 기준 유효 평점 10개 이상, Positive 5개 이상인 사용자 선정
- 작품별 대표 판본의 제목, 저자, 설명을 추출하고 TF-IDF 적용
- 전체 사용자 행동을 기반으로 생성된 메타데이터는 Content-based Filtering 입력에서 제외
- 작품 단위 통합 후 사용자별 Train / Validation / Test를 80:10:10으로 분할
- 모든 모델에 동일한 데이터 분할 및 추천 후보 집합 적용

## 3. Data Statistics

| 항목 | 통합 전 | 작품 단위 통합 후 |
|---|---:|---:|
| 추천 대상 수 | 93,398 | 34,916 |
| 상호작용 수 | 34,919,254 | 34,618,729 |

동일 작품의 여러 판본을 통합하는 과정에서 300,525건의 상호작용이 감소하였습니다. 이를 통해 동일 작품의 중복 추천과 판본 간 데이터 누출을 방지하고자 하였습니다.

## 4. Evaluation

- Recall@10
- NDCG@10
- Catalog Coverage@10
- Long-tail Recommendation Ratio
- Tail Recall@10

작품 인기도 및 Long-tail 기준은 Train 데이터에서만 산출합니다.

Evaluation은 프로젝트 후반부에 변경될 수 있습니다.