"""CatBoost on original columns or treatment-process features."""

from dataclasses import dataclass

from catboost import CatBoostClassifier
import pandas as pd

from models.features import add_treatment_features
from models.preprocessing import category_text, column_types, numeric_frame


@dataclass(frozen=True)
class FittedCatBoost:
    model: CatBoostClassifier
    numeric: list
    categorical: list

    def prepare(self, frame):
        return pd.concat(
            [numeric_frame(frame, self.numeric), category_text(frame, self.categorical)],
            axis=1,
        )

    def predict(self, frame):
        return self.model.predict_proba(self.prepare(frame))[:, 1]


def fit_catboost(
    train, target, *, iterations=450, depth=6, learning_rate=0.05, l2_leaf_reg=3.0, seed=42,
):
    numeric, categorical = column_types(train)
    model = CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg,
        loss_function="Logloss",
        cat_features=categorical,
        random_seed=seed,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    )
    fitted = FittedCatBoost(model, numeric, categorical)
    model.fit(fitted.prepare(train), target)
    return fitted


def predict_catboost(train, target, inference, *, iterations=450, seed=42):
    return fit_catboost(train, target, iterations=iterations, seed=seed).predict(inference)


def predict_catboost_features(train, target, inference, *, iterations=450, seed=42):
    return predict_catboost(
        add_treatment_features(train),
        target,
        add_treatment_features(inference),
        iterations=iterations,
        seed=seed,
    )
