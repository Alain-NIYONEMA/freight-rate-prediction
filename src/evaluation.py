from __future__ import annotations

import numpy as np
import pandas as pd


def metrics(actual, predicted) -> dict:
    actual = np.asarray(actual, float)
    predicted = np.asarray(predicted, float)
    error = predicted - actual
    ape = np.abs(error) / actual
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAPE_%": float(100 * np.mean(ape)),
        "MedAPE_%": float(100 * np.median(ape)),
        "R2": float(1 - np.sum(error**2) / np.sum((actual - actual.mean()) ** 2)),
    }


TIME_FOLDS = [
    ("train Jan-Jun -> test Jul-Aug", "2025-07-01", "2025-08-31"),
    ("train Jan-Aug -> test Sep-Oct", "2025-09-01", "2025-10-31"),
]


def time_split(df: pd.DataFrame, start: str, end: str):
    dates = pd.to_datetime(df["date"])
    train_mask = dates < pd.Timestamp(start)
    test_mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    return train_mask.to_numpy(), test_mask.to_numpy()
