"""Apply schema decisions learned from the current training fold."""

import pandas as pd


def column_types(train):
    numeric = train.select_dtypes(include=["number", "bool"]).columns.to_list()
    categorical = train.columns.difference(numeric, sort=False).to_list()
    return numeric, categorical


def numeric_frame(frame, columns):
    return frame[columns].apply(pd.to_numeric, errors="coerce").astype("float32")


def category_text(frame, columns):
    return frame[columns].astype("string").fillna("__MISSING__").astype(str)
