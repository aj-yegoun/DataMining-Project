# Content-Based Filtering & Item-Based Collaborative Filtering

## 1. Installation

프로젝트 루트 디렉토리에서 필요한 라이브러리를 설치합니다.

```powershell
python -m pip install -r src/requirements_filtering.txt
```

## 2. Execution

모든 명령어는 프로젝트 루트 디렉토리에서 실행합니다.

### 2.1. Smoke Test

전체 실험에 앞서 코드의 정상 동작을 확인하기 위해 10명의 사용자를 대상으로 평가합니다.

```powershell
python src/content_based.py --split validation --max-users 10 --output-dir outputs/cbf_smoke
python src/item_based_cf.py --split validation --max-users 10 --output-dir outputs/itemcf_smoke
```

`--max-users`를 통해 평가 대상 사용자 수를 조절할 수 있습니다.
현재 설정은 평가 대상 사용자 10명을 대상으로 평가합니다.

Item-Based CF는 평가 사용자 수와 관계없이 전체 Train 데이터를 기반으로 아이템 간 유사도를 계산하므로 실행 시간이 크게 단축되지 않을 수 있습니다.

### 2.2. Validation

**Content-Based Filtering**

```powershell
python src/content_based.py --split validation --output-dir results/cbf/validation
```

**Item-Based Collaborative Filtering**

```powershell
python src/item_based_cf.py --split validation --neighbors 50 --block-size 32 --bias-reg 25 --output-dir results/itemcf/validation
```

### 2.3. Test

Validation을 통해 하이퍼파라미터를 확정한 뒤 최종 평가를 진행한다.

현재 코드는 확정된 하이퍼파라미터를 통해 작성된 코드이다.

```powershell
python src/content_based.py --split test --output-dir results/cbf/test
python src/item_based_cf.py --split test --neighbors 50 --block-size 32 --bias-reg 25 --output-dir results/itemcf/test
```

## 3. Source Files

| 파일 | 설명 |
|---|---|
| `common.py` | 공통 데이터 처리 및 평가 |
| `content_based.py` | Content-Based Filtering 구현 |
| `item_based_cf.py` | Item-Based Collaborative Filtering 구현 |
| `requirements_filtering.txt` | 실행에 필요한 라이브러리 |

## 4. Reference Results

기존 실험에서 측정한 Recall@10은 다음과 같다.

| Algorithm | Recall@10 |
|---|---:|
| Content-Based Filtering | 0.120045 |
| Item-Based Collaborative Filtering | 0.057182 |

## 5. Notes

- `work_id`와 `user_id`는 문자열로 처리함.
- `common.py`를 수정할 경우, 두 알고리즘의 데이터 처리 및 평가에 모두 영향을 미침. (수정에 주의)
- 알고리즘별 구현은 각 Python 파일에서 수정 가능.
