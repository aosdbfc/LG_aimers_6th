"""Shared stratified folds, out-of-fold probabilities and subgroup metrics."""

from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from competition import check_probabilities, treatment_groups


SEED = 42
FOLDS = 5


@dataclass(frozen=True)
class Predictions:
    oof: np.ndarray
    test: np.ndarray
    seconds: tuple


def make_splits(target, n_splits=FOLDS, seed=SEED):
    if n_splits < 2 or target.value_counts().min() < n_splits:
        raise ValueError("Each label must have at least n_splits examples.")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(target)), target))


def analysis_partitions(target, seed=SEED):
    """Reserve about 60% for EDA, 20% for interpretation and 20% for final evaluation."""
    development, holdout = make_splits(target, seed=seed)[0]
    explore, importance = make_splits(target.iloc[development], n_splits=4, seed=seed)[0]
    return {
        "exploration": development[explore],
        "importance": development[importance],
        "development": development,
        "holdout": holdout,
    }


def cross_fit(data, splits, predict):
    oof = np.full(len(data.train), np.nan)
    test_sum = np.zeros(len(data.test))
    durations = []
    for fit_rows, valid_rows in splits:
        start = perf_counter()
        # Fit on fit_rows only. Send both prediction sets through the same feature schema.
        prediction_frame = pd.concat([data.train.iloc[valid_rows], data.test], ignore_index=True)
        values = check_probabilities(
            predict(data.train.iloc[fit_rows], data.target.iloc[fit_rows], prediction_frame),
            len(prediction_frame),
        )
        oof[valid_rows] = values[:len(valid_rows)]
        test_sum += values[len(valid_rows):]
        durations.append(round(perf_counter() - start, 3))
    return Predictions(check_probabilities(oof, len(data.train)), test_sum / len(splits), tuple(durations))


def _metrics(actual, probabilities):
    count = len(actual)
    positives = int(np.sum(actual))
    has_both_classes = 0 < positives < count
    return {
        "samples": count,
        "positives": positives,
        "roc_auc": float(roc_auc_score(actual, probabilities)) if has_both_classes else None,
        "average_precision": (
            float(average_precision_score(actual, probabilities)) if has_both_classes else None
        ),
        "log_loss": float(log_loss(actual, probabilities, labels=[0, 1])),
    }


def score_predictions(frame, target, probabilities):
    """Score a validation set overall and within each treatment type."""
    actual = np.asarray(target)
    probabilities = check_probabilities(probabilities, len(actual))
    groups = treatment_groups(frame).to_numpy()
    by_treatment = {}
    for treatment in sorted(set(groups)):
        index = groups == treatment
        by_treatment[treatment] = _metrics(actual[index], probabilities[index])
    return {"overall": _metrics(actual, probabilities), "by_treatment": by_treatment}


def evaluate(data, splits, predictions):
    target = data.target.to_numpy()
    probabilities = check_probabilities(predictions.oof, len(target))
    folds = []
    for number, (_, valid_rows) in enumerate(splits, 1):
        folds.append({
            "fold": number,
            **_metrics(target[valid_rows], probabilities[valid_rows]),
            "fit_and_predict_seconds": predictions.seconds[number - 1],
        })
    summary = score_predictions(data.train, target, probabilities)
    auc_values = [fold["roc_auc"] for fold in folds]
    return {
        "overall_oof": summary["overall"],
        "fold_roc_auc_mean": float(np.mean(auc_values)),
        "fold_roc_auc_std": float(np.std(auc_values)),
        "by_treatment": summary["by_treatment"],
        "folds": folds,
    }


def write_validation(path, reports, seed, n_splits, submission_model):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "n_splits": n_splits,
        "submission_model": submission_model,
        "models": reports,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
