"""ExtraTrees reference inspired by the official DACON baseline."""

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import OrdinalEncoder

from models.preprocessing import category_text, column_types, numeric_frame


def predict_extra_trees(train, target, inference, *, n_estimators=100, seed=42):
    numeric, categorical = column_types(train)
    train_values = numeric_frame(train, numeric).fillna(0).to_numpy()
    inference_values = numeric_frame(inference, numeric).fillna(0).to_numpy()

    if categorical:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        train_categories = encoder.fit_transform(category_text(train, categorical))
        inference_categories = encoder.transform(category_text(inference, categorical))
        train_values = np.column_stack([train_values, train_categories])
        inference_values = np.column_stack([inference_values, inference_categories])

    model = ExtraTreesClassifier(
        n_estimators=n_estimators, random_state=seed, n_jobs=4,
    )
    model.fit(train_values, target)
    return model.predict_proba(inference_values)[:, 1]
