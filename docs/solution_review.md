# LG Aimers 6기 | 공개 풀이와 검증 설계

이 저장소는 온라인 예선 **236452**의 이진 레이블과 ROC-AUC를 사용합니다. 오프라인 본선 **236476**은 연속 확률 레이블과 Brier Score를 사용했습니다. [예선 평가 규칙](https://dacon.io/competitions/official/236452/overview/rules) · [본선 데이터](https://dacon.io/competitions/official/236476/data)

## 대회 자료에서 가져온 실험 질문

| 공개 자료 | 확인한 접근 | 이 저장소의 실험 |
| --- | --- | --- |
| [DACON 공식 베이스라인](https://dacon.io/competitions/official/236452/codeshare/12166) | ExtraTrees로 임신 성공 확률 예측 | 01에서 범주 인코딩을 학습 fold마다 적합하고 공통 5-fold로 평가 |
| [예선 Private 3위 하은없는하은팀](https://dacon.io/competitions/official/236452/codeshare/12308) | 파생변수와 CatBoost를 결합한 풀이 공개 | 02와 03에서 CatBoost 설정을 고정하고 시술 이력·연령대·배아 특성의 추가 효과를 비교 |
| [예선 Private 13위 code7monkey](https://dacon.io/competitions/official/236452/codeshare/12296) | 횟수의 합·차 특성을 실험했고, 앙상블에 낮은 가중치의 LightGBM도 포함했다고 설명 | 03의 행 단위 횟수 차이와 06의 CatBoost·LightGBM 고정 비중 평균을 검증 |

예선 Private 리더보드에는 PoBu 0.74377, 저세계아이돌 0.74297, 하은없는하은팀 0.74281이 각각 1~3위로 기록돼 있습니다. 위 표의 노트북은 공개 설명에서 얻은 실험 질문을 바탕으로 작성했습니다. [예선 리더보드](https://dacon.io/en/competitions/official/236452/leaderboard)

## 피처와 검증에서 확인할 점

1. **결측 분포를 시술 유형별로 점검합니다.** 00에서는 IVF·DI별로 결측률이 달라지는 열을 찾습니다. 02의 CatBoost는 수치형 결측을 유지하고, 03은 배아 관련 기록 중 빠진 열의 개수를 추가합니다. 표본 수와 결측 비율을 같이 보면 시술 유형의 구성 차이를 읽을 수 있습니다.
2. **횟수와 연령대의 표기가 가진 정보를 유지합니다.** `6회 이상`은 6을 하한 숫자로 추가하면서 원본 범주도 씁니다. 연령대는 하한 나이를 추출합니다. 배아 이식 수와 생성 수의 비율은 둘 다 관측되고 분모가 양수인 행에서만 계산합니다. 서로 다른 시점의 배아 기록이 포함될 수 있어 이 비율은 모델 입력 특성으로 해석합니다.
3. **시술별 순위와 전체 순위를 함께 봅니다.** 05는 기준을 충족한 시술 유형에서 전체 CatBoost 40%, 유형별 CatBoost 60%를 적용합니다. 한 유형 안에서 AUC가 올라가도, 다른 유형과 비교한 확률의 순서가 달라져 전체 AUC는 낮아질 수 있습니다. 03과 05의 변화는 전체와 유형별로 확인합니다.
4. **가중치를 고정한 상태에서 앙상블을 평가합니다.** 06의 평균 비중은 50:50으로 정해 둡니다. 개별 OOF AUC와 평균 OOF AUC를 비교하고, 순위 상관으로 두 모델이 비슷한 샘플에 높은 값을 주는지 봅니다.

## 검증 단위

- 5-fold `StratifiedKFold`에 seed 42를 사용합니다. 공식 데이터의 ID는 샘플 ID이며, 이 저장소의 분할 단위도 데이터 행입니다.
- 인코딩과 범주 목록은 학습 fold에서 결정합니다. 파생변수는 각 행의 입력값만 이용합니다. OOF 행의 레이블은 해당 행을 예측한 모델의 학습에 들어가지 않습니다.
- ROC-AUC가 공식 지표입니다. 클래스 불균형의 영향을 함께 보기 위해 Average Precision을 기록하고, 확률 오차는 Log Loss로 보조 확인합니다. 한 클래스만 있는 시술군의 AUC·Average Precision은 JSON에서 `null`로 기록합니다.
- `validation.json`의 `overall_oof`는 전체 OOF 예측에 점수를 한 번 계산한 값입니다. `fold_roc_auc_mean`은 fold별 점수의 평균이므로 두 값이 다를 수 있습니다.

00에서 비교 후보를 만들고 07에서 순열이나 묶음 제거로 확인합니다. 08의 Optuna 설정은 개발 데이터에서 고르고 최종 홀드아웃에서 기본 설정과 비교합니다. [인사이트 검증 가이드](analysis_workflow.md)

[노트북 목록](../README.md#모델링-노트북)
