"""Load DACON 236452 files and write probabilities in submission order."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "임신 성공 여부"
TREATMENT = "시술 유형"


@dataclass(frozen=True)
class CompetitionData:
    train: pd.DataFrame
    target: pd.Series
    test: pd.DataFrame
    sample: pd.DataFrame
    submission_order: np.ndarray


def _read_csv(path):
    return pd.read_csv(path, dtype={"ID": "string"}, encoding="utf-8-sig", low_memory=False)


def _ids(frame, filename):
    if "ID" not in frame:
        raise ValueError(f"{filename} must contain ID.")
    ids = frame["ID"]
    if ids.isna().any() or ids.str.strip().eq("").any() or not ids.is_unique:
        raise ValueError(f"{filename} needs nonempty, unique ID values.")
    return pd.Index(ids)


def load_competition(data_dir):
    data_dir = Path(data_dir)
    training = _read_csv(data_dir / "train.csv")
    test = _read_csv(data_dir / "test.csv")
    sample = _read_csv(data_dir / "sample_submission.csv")

    _ids(training, "train.csv")
    test_ids = _ids(test, "test.csv")
    sample_ids = _ids(sample, "sample_submission.csv")
    if set(sample.columns) != {"ID", "probability"}:
        raise ValueError("The sample submission must contain ID and probability.")
    order = test_ids.get_indexer(sample_ids)
    if test.empty or len(test_ids) != len(sample_ids) or (order < 0).any():
        raise ValueError("Test and submission template must have the same IDs.")
    if TARGET not in training or TARGET in test:
        raise ValueError(f"{TARGET} must be present in train.csv only.")
    target = pd.to_numeric(training.pop(TARGET), errors="raise")
    if not target.isin([0, 1]).all() or target.nunique() != 2:
        raise ValueError("Training labels must include both 0 and 1.")

    train_features = training.drop(columns="ID")
    test_features = test.drop(columns="ID")
    if TREATMENT not in train_features or set(train_features) != set(test_features):
        raise ValueError("Train and test must share the features including 시술 유형.")

    return CompetitionData(
        train=train_features,
        target=target.astype(np.int8),
        test=test_features[train_features.columns],
        sample=sample,
        submission_order=order,
    )


def treatment_groups(frame):
    return frame[TREATMENT].astype("string").str.strip().str.upper().fillna("MISSING")


def check_probabilities(probabilities, length):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (length,) or not np.isfinite(probabilities).all():
        raise ValueError(f"Expected {length} finite probabilities.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be in [0, 1].")
    return probabilities


def save_submission(data, probabilities, output_path):
    probabilities = check_probabilities(probabilities, len(data.test))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission = data.sample.copy()
    submission["probability"] = probabilities[data.submission_order]
    submission.to_csv(output_path, index=False, encoding="utf-8")
