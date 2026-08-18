"""
Data loading and time-based train/validation/test splitting for the
credit-card-fraud dataset (Kaggle / ULB "Credit Card Fraud Detection").

The dataset contains ~284,807 transactions made by European cardholders over
two days in September 2013. Features V1-V28 are the result of a PCA
transformation applied by the original authors for confidentiality; only
`Time` (seconds elapsed since the first transaction) and `Amount` are in
their raw, interpretable form. `Class` is the label (1 = fraud, 0 = genuine).

Design decision -- time-based split, not random split:
In a real deployment, a fraud model is trained on past transactions and used
to score *future* ones. A random train/test split would let the model
implicitly learn from transactions that, chronologically, happen after some
of its test transactions -- which never happens in production and can make
offline metrics look better than they would in reality. So we split strictly
by time: earliest transactions for training, a middle slice for validation,
and the most recent slice held out as the untouched test set.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


RAW_FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
LABEL_COLUMN = "Class"


@dataclass
class DataSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def load_raw(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = set(RAW_FEATURE_COLUMNS + [LABEL_COLUMN]) - set(df.columns)
    if missing:
        raise ValueError(f"creditcard.csv is missing expected columns: {missing}")
    return df


def time_based_split(
    df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15
) -> DataSplit:
    """Split by `Time` quantiles rather than randomly, so validation and test
    always come strictly after everything the model was trained on."""
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("train_frac and val_frac must be in (0, 1) and sum to < 1")

    df_sorted = df.sort_values("Time").reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train = df_sorted.iloc[:train_end].reset_index(drop=True)
    val = df_sorted.iloc[train_end:val_end].reset_index(drop=True)
    test = df_sorted.iloc[val_end:].reset_index(drop=True)
    return DataSplit(train=train, val=val, test=test)


def fraud_rate(df: pd.DataFrame) -> float:
    return float(df[LABEL_COLUMN].mean())
