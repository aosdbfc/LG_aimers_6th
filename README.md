# LG Aimers 6기 | 난임 시술 기록 기반 임신 성공 여부 예측

LG Aimers 6기 온라인 해커톤 **DACON 236452**의 정형 데이터 이진 분류 과제입니다. 시술 기록마다 임신 성공 확률을 예측하며, 대회는 **ROC-AUC**로 평가합니다. [대회 안내](https://dacon.io/competitions/official/236452/overview/description) · [평가 규칙](https://dacon.io/competitions/official/236452/overview/rules)

## 모델링 노트북

| 노트북 | 검증할 질문 | 모델 코드 |
| --- | --- | --- |
| [00. 데이터 탐색](notebooks/00_data_audit.ipynb) | IVF·DI의 결측·양성 비율 차이에서 어떤 가설을 세울 수 있는가? | [입력 및 제출 처리](competition.py) |
| [01. ExtraTrees 베이스라인](notebooks/01_extra_trees_baseline.ipynb) | 공식 기준 모델의 공통 검증 점수와 편차는 얼마인가? | [ExtraTrees](models/extra_trees.py) |
| [02. CatBoost 기본형](notebooks/02_catboost_raw.ipynb) | 원본 범주형 열만으로 어디까지 예측할 수 있는가? | [CatBoost](models/catboost_model.py) |
| [03. CatBoost + 파생변수](notebooks/03_catboost_features.ipynb) | 시술 이력과 배아 기록을 조합하면 순위가 달라지는가? | [파생변수](models/features.py) |
| [04. LightGBM + 파생변수](notebooks/04_lightgbm_features.ipynb) | 같은 입력에서 다른 부스팅 모델의 AUC와 비용은 어떤가? | [LightGBM](models/lightgbm_model.py) |
| [05. IVF·DI 전문가](notebooks/05_treatment_experts.ipynb) | 시술 유형별로 학습한 모델을 함께 쓰면 개선되는가? | [유형별 CatBoost](models/treatment_experts.py) |
| [06. OOF 확률 앙상블](notebooks/06_oof_blend.ipynb) | CatBoost와 LightGBM을 평균하면 단독 모델보다 나은가? | [OOF 평균](models/ensemble.py) |
| [07. 피처 중요도](notebooks/07_feature_importance.ipynb) | 중요한 열을 섞거나 파생변수 묶음을 제거하면 검증 AUC가 어떻게 달라지는가? | [CatBoost](models/catboost_model.py) |
| [08. Optuna 튜닝](notebooks/08_optuna_catboost.ipynb) | 내부 CV에서 고른 설정이 최종 홀드아웃에서도 개선되는가? | [튜닝 목적 함수](notebooks/08_optuna_catboost.ipynb) |

## 비교 방법

- **02 ↔ 03**은 CatBoost의 설정을 맞춰 파생변수의 영향을 봅니다.
- **03 ↔ 05**는 전체 모델에 시술 유형별 모델을 추가했을 때의 변화를 봅니다.
- **03·04 ↔ 06**은 고정 가중 평균이 각 모델의 OOF 순위를 개선하는지 확인합니다.

전체 OOF ROC-AUC, 5개 fold의 AUC 평균·표준편차, IVF·DI별 표본 수와 AUC를 기록합니다. Average Precision과 Log Loss도 함께 저장합니다. [상위 풀이와 비교 설계](docs/solution_review.md)

## 인사이트 검증 흐름

00에서 관측한 차이를 표본 수와 함께 기록하고, 07에서 검증 데이터의 순열 중요도와 묶음 제거 실험으로 확인합니다. 08은 개발 구간의 3-fold로 Optuna를 실행하고, 최종 홀드아웃에서 동일 조건의 기본 모델과 비교합니다. [인사이트 해석과 결과 파일](docs/analysis_workflow.md)

## 실행

1. Python 3.10 이상 환경에서 `python -m pip install -r requirements.txt`를 실행합니다.
2. `train.csv`, `test.csv`, `sample_submission.csv`를 `data/236452/`에 둡니다. [데이터 안내](data/README.md)
3. 원하는 노트북을 열고 위에서부터 실행합니다. 결과는 `runs/<노트북 이름>/`에 저장됩니다. 01–06과 08은 `submission.csv`를 생성합니다.

대회 원본 기준 검증 점수는 원본 CSV로 실행한 뒤 기록합니다.
