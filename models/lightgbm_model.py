"""LightGBM with categorical levels fitted on the training fold."""

from lightgbm import LGBMClassifier
import pandas as pd

from models.features import add_treatment_features
from models.preprocessing import column_types, numeric_frame


def _prepare(frame, numeric, levels):
    prepared = numeric_frame(frame, numeric)
    for column, categories in levels.items():
        prepared[column] = pd.Categorical(frame[column].astype("string"), categories=categories)
    # Numeric feature names work for LightGBM even when source headers contain punctuation.
    prepared.columns = [f"feature_{index}" for index in range(len(prepared.columns))]
    return prepared


def predict_lightgbm_features(train, target, inference, *, n_estimators=450, seed=42):
    train = add_treatment_features(train)
    inference = add_treatment_features(inference)
    numeric, categorical = column_types(train)
    levels = {column: train[column].dropna().astype(str).unique() for column in categorical}
    train_frame = _prepare(train, numeric, levels)
    inference_frame = _prepare(inference, numeric, levels)

    model = LGBMClassifier(
        n_estimators=n_estimators,
        num_leaves=31,
        learning_rate=0.04,
        min_child_samples=30,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=4,
        verbosity=-1,
    )
    model.fit(train_frame, target)
    return model.predict_proba(inference_frame)[:, 1]
