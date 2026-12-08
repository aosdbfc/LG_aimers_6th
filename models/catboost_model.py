"""CatBoost on original columns or treatment-process features."""

from catboost import CatBoostClassifier
import pandas as pd

from models.features import add_treatment_features
from models.preprocessing import category_text, column_types, numeric_frame


def predict_catboost(train, target, inference, *, iterations=450, seed=42):
    numeric, categorical = column_types(train)
    train_frame = pd.concat([numeric_frame(train, numeric), category_text(train, categorical)], axis=1)
    inference_frame = pd.concat(
        [numeric_frame(inference, numeric), category_text(inference, categorical)], axis=1
    )

    model = CatBoostClassifier(
        iterations=iterations,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        cat_features=categorical,
        random_seed=seed,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(train_frame, target)
    return model.predict_proba(inference_frame)[:, 1]


def predict_catboost_features(train, target, inference, *, iterations=450, seed=42):
    return predict_catboost(
        add_treatment_features(train),
        target,
        add_treatment_features(inference),
        iterations=iterations,
        seed=seed,
    )
