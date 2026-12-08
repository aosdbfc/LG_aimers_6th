"""Blend pooled CatBoost with IVF/DI experts when each has enough data."""

from competition import treatment_groups
from models.catboost_model import predict_catboost
from models.features import add_treatment_features


def predict_treatment_experts(
    train, target, inference, *, iterations=450, seed=42,
    min_rows=1000, min_per_class=50, expert_weight=0.6,
):
    if min_rows < 2 or min_per_class < 1 or not 0 <= expert_weight <= 1:
        raise ValueError("Set positive training thresholds and an expert weight in [0, 1].")
    train_groups = treatment_groups(train).to_numpy()
    inference_groups = treatment_groups(inference).to_numpy()
    train_features = add_treatment_features(train)
    inference_features = add_treatment_features(inference)
    probabilities = predict_catboost(train_features, target, inference_features, iterations=iterations, seed=seed)

    for treatment in ("IVF", "DI"):
        fit_mask = train_groups == treatment
        prediction_mask = inference_groups == treatment
        if fit_mask.sum() < min_rows or not prediction_mask.any() or expert_weight == 0:
            continue
        labels = target.iloc[fit_mask]
        if labels.sum() < min_per_class or len(labels) - labels.sum() < min_per_class:
            continue
        expert = predict_catboost(
            train_features.iloc[fit_mask], labels, inference_features.iloc[prediction_mask],
            iterations=iterations, seed=seed,
        )
        pooled = probabilities[prediction_mask]
        probabilities[prediction_mask] = (1 - expert_weight) * pooled + expert_weight * expert
    return probabilities
