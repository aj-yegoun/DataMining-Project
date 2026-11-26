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

Validation을 통해 하이퍼파라미터를 확정한 뒤 최종 평가를 진행합니다.
(아직 하이퍼파라미터 확정이 안 되어, 확정 후 추가적으로 기입하겠습니다.)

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

기존 실험에서 측정한 Recall@10은 다음과 같습니다.

| Algorithm | Recall@10 |
|---|---:|
| Content-Based Filtering | 0.120045 |
| Item-Based Collaborative Filtering | 0.057182 |

동일한 데이터셋과 하이퍼파라미터를 사용하면 위 결과가 재현될 것으로 예상되나, 코드 구조 변경 이후 전체 재실행을 통한 검증은 진행하지 않았습니다.

## 5. Notes

- `work_id`와 `user_id`는 문자열로 처리합니다.
- `common.py`를 수정하면 두 알고리즘의 데이터 처리 및 평가에 모두 영향을 미칩니다.
- 알고리즘별 구현은 각 Python 파일에서 수정할 수 있습니다.
- Test 데이터는 하이퍼파라미터 선택에 사용하지 않습니다.

## 6. AI Usage

코드 구현 및 테스트 코드 작성 과정에서 생성형 AI의 도움을 받았습니다.

생성형 AI 정보는 아래와 같습니다.

- ChatGPT 6 Chat version
- 사용 일시: 11/18 ~ 11/25 (filtering 관련 코드 구현)