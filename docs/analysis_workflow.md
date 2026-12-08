# 관찰에서 검증으로 | LG Aimers 6기 분석 가이드

이 흐름은 시술 기록에서 관측한 패턴이 대회 예측에 기여하는지 확인합니다. 각 표와 점수는 DACON 원본 CSV를 로컬에서 실행해 계산합니다.

## 같은 seed로 세 구간 만들기

| 구간 | 전체 학습 데이터 중 비율 | 역할 |
| --- | --- | --- |
| 탐색용 | 약 60% | 00에서 결측률, 양성 비율, 연령·시술 횟수별 표본을 집계합니다. 07의 모델을 이 구간으로 학습합니다. |
| 중요도 검증용 | 약 20% | 07에서 순열 중요도 및 파생변수 제거 전후의 성능을 확인합니다. |
| 최종 홀드아웃 | 약 20% | 08에서 기본 설정과 튜닝 설정의 일반화 성능을 같은 행으로 비교합니다. |

08의 개발 데이터는 탐색용과 중요도 검증용을 합친 구간입니다. Optuna는 개발 데이터에서 제한한 층화 표본의 내부 3-fold만 사용합니다. 두 설정의 최종 비교는 전체 개발 데이터에 각각 다시 적합한 뒤 수행합니다. 01–06의 5-fold OOF는 별도의 비교 프로토콜이므로, 해당 표에서는 같은 평가 구간에서 얻은 결과끼리 비교합니다.

## 관찰과 가설 연결

| 관찰할 데이터 | 검증할 가설 | 실험과 판단 기준 |
| --- | --- | --- |
| IVF와 DI에서 배아 관련 열의 결측률이 다르다. | 결측이 시술 과정의 구성을 반영할 수 있다. | 00에서 각 유형 내부의 결측·관측 행 양성 비율을 대조합니다. 03과 05에서는 유형별 AUC와 전체 AUC의 변화를 함께 봅니다. |
| 같은 시술 유형에서 연령대나 이전 시술 횟수별 양성 비율이 다르다. | 연령과 시술 이력을 표현한 파생변수가 예측 순위를 보완할 수 있다. | 07에서 원본 열을 유지한 채 연령·시술 횟수 파생변수 묶음만 제거하고, 동일 검증 행에서 전체와 유형별 AUC 변화를 확인합니다. |
| 모델 내부 중요도 순위와 순열 이후 AUC 하락 순위가 다르다. | 모델이 해당 열을 사용해도 비슷한 정보를 가진 다른 열이 그 역할을 보완할 수 있다. | 07의 내부 중요도, 순열 AUC 하락 평균·반복 표준편차, 배아·이력 파생변수 묶음 제거 결과를 같이 봅니다. |
| Optuna의 내부 평균 AUC가 기본 설정보다 높다. | 튜닝한 설정이 별도의 표본에서도 더 나은 순위를 만들 수 있다. | 08의 최종 홀드아웃에서 AUC 차이, Average Precision, Log Loss와 IVF·DI 표본 수를 기록합니다. 내부 점수는 파라미터 선택에 사용합니다. |

결측률 차이와 양성 비율 차이는 퍼센트포인트로 기록합니다. 차이를 비교하는 두 집단의 행 수를 확인하고, 희소한 구간은 후보 우선순위에서 제외합니다. 집계표는 변수와 레이블의 관계를 탐색하는 자료입니다. 순열 중요도는 한 모델과 평가 데이터에서의 예측 기여를 보여 줍니다. 여러 피처가 비슷한 정보를 담을 때 이 값이 나뉠 수 있으므로, 묶음 제거 결과와 같이 해석합니다. [순열 중요도 설명](https://scikit-learn.org/stable/modules/permutation_importance.html)

## 실행 파일과 결과 읽기

| 노트북 | 핵심 결과 파일 |
| --- | --- |
| [00. 데이터 분석과 가설](../notebooks/00_data_audit.ipynb) | `insight_candidates.csv`와 결측·구간별 집계 CSV |
| [07. 피처 중요도](../notebooks/07_feature_importance.ipynb) | `feature_importance.csv`, `family_ablation.csv`, `feature_importance.png` |
| [08. Optuna 튜닝](../notebooks/08_optuna_catboost.ipynb) | `trials.csv`, `best_params.json`, `validation.json`, `submission.csv` |

07은 모델 내부 중요도 상위 열에 대해 순열 실험을 실행합니다. 00에서 관찰한 개별 특성은 07의 `CANDIDATE_FEATURES`에 넣어 같은 순열 실험을 할 수 있습니다. 양수인 `permutation_auc_drop_mean`은 해당 열을 섞었을 때 평균적으로 AUC가 낮아졌다는 뜻입니다. `auc_delta_vs_full`은 파생변수를 제거한 모델의 AUC에서 전체 파생변수 모델 AUC를 뺀 값입니다. [CatBoost 중요도 방식](https://catboost.ai/docs/en/concepts/fstr)

08은 기본 설정을 첫 trial로 넣고, seed를 지정한 TPE로 트리 수·깊이, 학습률, L2 규제를 탐색합니다. 기본 16회이며, 실험 시간 설정은 실행 중인 trial 종료 후 다음 trial을 시작할지 판단하는 데 사용합니다. 개발 데이터에서 고른 설정을 전체 학습 데이터에 다시 적합해 제출 파일을 만듭니다. [Optuna TPE](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html) · [Study 기록](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html)
