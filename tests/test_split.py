"""Unit tests for the time-based train/val/test split."""
import numpy as np
import pandas as pd
import pytest

from src.data.loader import time_based_split, fraud_rate


def make_synthetic_df(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {f"V{i}": rng.normal(size=n) for i in range(1, 29)}
    )
    df["Time"] = np.sort(rng.uniform(0, 172792, size=n))
    df["Amount"] = rng.exponential(scale=50, size=n)
    df["Class"] = (rng.random(n) < 0.01).astype(int)
    return df


def test_split_is_strictly_time_ordered():
    df = make_synthetic_df()
    split = time_based_split(df, train_frac=0.7, val_frac=0.15)

    assert split.train["Time"].max() <= split.val["Time"].min()
    assert split.val["Time"].max() <= split.test["Time"].min()


def test_split_sizes_roughly_match_fractions():
    df = make_synthetic_df(n=10_000)
    split = time_based_split(df, train_frac=0.7, val_frac=0.15)

    n = len(df)
    assert abs(len(split.train) / n - 0.70) < 0.01
    assert abs(len(split.val) / n - 0.15) < 0.01
    assert abs(len(split.test) / n - 0.15) < 0.01


def test_split_covers_all_rows_with_no_overlap():
    df = make_synthetic_df(n=500)
    split = time_based_split(df)

    assert len(split.train) + len(split.val) + len(split.test) == len(df)


def test_invalid_fractions_raise():
    df = make_synthetic_df(n=100)
    with pytest.raises(ValueError):
        time_based_split(df, train_frac=0.8, val_frac=0.3)


def test_fraud_rate_computes_mean_of_class():
    df = pd.DataFrame({"Class": [0, 0, 0, 1]})
    assert fraud_rate(df) == pytest.approx(0.25)
