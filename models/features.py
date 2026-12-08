"""Row-wise features for treatment history and recorded procedure counts."""

import pandas as pd


CYCLE_COLUMNS = {
    "총 시술 횟수": "total",
    "클리닉 내 총 시술 횟수": "clinic",
    "IVF 시술 횟수": "ivf",
    "DI 시술 횟수": "di",
}
EMBRYO_COLUMNS = (
    "총 생성 배아 수",
    "이식된 배아 수",
    "저장된 배아 수",
    "배아 이식 경과일",
)


def _count_lower_bound(series):
    text = series.astype("string").str.strip()
    marked_count = text.str.extract(r"^(\d+)\s*회(?:\s*이상)?$", expand=False)
    value = pd.to_numeric(text, errors="coerce").fillna(pd.to_numeric(marked_count, errors="coerce"))
    return value.where(value >= 0).astype("float32")


def _ratio(numerator, denominator):
    return numerator.div(denominator.where(denominator > 0)).astype("float32")


def add_treatment_features(frame):
    """The original columns retain missingness and top-coding information."""
    result = frame.copy()
    counts = {}
    for original, suffix in CYCLE_COLUMNS.items():
        if original in frame:
            count = _count_lower_bound(frame[original])
            counts[suffix] = count
            result[f"fe_cycles_{suffix}"] = count

    if "시술 당시 나이" in frame:
        age = frame["시술 당시 나이"].astype("string").str.extract(r"(\d+)", expand=False)
        result["fe_age_band_lower"] = pd.to_numeric(age, errors="coerce").astype("float32")

    if "total" in counts:
        total = counts["total"]
        for group in ("clinic", "ivf", "di"):
            if group in counts:
                result[f"fe_{group}_cycles_over_total"] = _ratio(counts[group], total)
        if "clinic" in counts:
            difference = total - counts["clinic"]
            result["fe_total_minus_clinic_cycles"] = difference.where(difference >= 0)

    if {"총 생성 배아 수", "이식된 배아 수"}.issubset(frame):
        created = _count_lower_bound(frame["총 생성 배아 수"])
        transferred = _count_lower_bound(frame["이식된 배아 수"])
        result["fe_transferred_over_created"] = _ratio(transferred, created)

    recorded_columns = [column for column in EMBRYO_COLUMNS if column in frame]
    if recorded_columns:
        result["fe_embryo_missing_fields"] = frame[recorded_columns].isna().sum(axis=1)
    return result
