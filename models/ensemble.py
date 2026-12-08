"""Average predictions from the same folds at fixed weights."""

from evaluation import Predictions


def mean_blend(catboost, lightgbm):
    return Predictions(
        oof=(catboost.oof + lightgbm.oof) / 2,
        test=(catboost.test + lightgbm.test) / 2,
        seconds=tuple(round(left + right, 3) for left, right in zip(catboost.seconds, lightgbm.seconds)),
    )
