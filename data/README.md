# DACON 236452 데이터

[공식 데이터 탭](https://dacon.io/competitions/official/236452/data)에서 이용 권한이 있는 CSV를 받아 아래 경로에 둡니다.

| 경로 | 내용 |
| --- | --- |
| `data/236452/train.csv` | 시술 특성, 샘플 ID, 이진 레이블 `임신 성공 여부` |
| `data/236452/test.csv` | 예측 대상 시술 특성과 샘플 ID |
| `data/236452/sample_submission.csv` | 제출할 ID 순서 및 `probability` 열 |

공식 안내의 학습 표본은 256,351개, 테스트 표본은 90,067개이며 시술 특성은 67개입니다. 열의 정의는 공식 데이터 탭의 `데이터 명세.xlsx`에서 확인할 수 있습니다. [DACON 데이터 설명](https://dacon.io/competitions/official/236452/data)

학습 입력에서 ID와 레이블을 제거하고, 제출 확률은 템플릿의 ID 순서에 맞춥니다. 원본 데이터와 실행 결과는 로컬에 둡니다. [데이터 이용·누수 규칙](https://dacon.io/competitions/official/236452/overview/rules)
