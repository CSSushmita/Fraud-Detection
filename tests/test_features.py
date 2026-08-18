"""Unit tests for feature engineering, using small synthetic frames."""
import numpy as np
import pandas as pd
import pytest

from src.features.engineering import FraudFeatureEngineer, PCA_COLUMNS


def make_synthetic_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({col: rng.normal(size=n) for col in PCA_COLUMNS})
    df["Time"] = rng.uniform(0, 172792, size=n)
    df["Amount"] = rng.exponential(scale=50, size=n)
    df["Class"] = (rng.random(n) < 0.05).astype(int)
    return df


def test_transform_before_fit_raises():
    df = make_synthetic_df()
    fe = FraudFeatureEngineer()
    with pytest.raises(RuntimeError):
        fe.transform(df)


def test_fit_transform_adds_expected_columns():
    df = make_synthetic_df()
    fe = FraudFeatureEngineer().fit(df)
    out = fe.transform(df)

    for col in ["hour_sin", "hour_cos", "amount_log", "amount_percentile", "pca_norm"]:
        assert col in out.columns


def test_hour_features_are_bounded_and_cyclical():
    df = make_synthetic_df()
    fe = FraudFeatureEngineer().fit(df)
    out = fe.transform(df)

    assert out["hour_sin"].between(-1.0001, 1.0001).all()
    assert out["hour_cos"].between(-1.0001, 1.0001).all()

    # Times exactly 24h apart should produce (numerically) identical hour encodings.
    row = df.iloc[[0]].copy()
    row_next_day = row.copy()
    row_next_day["Time"] = row_next_day["Time"] + 86400
    out_row = fe.transform(row)
    out_next = fe.transform(row_next_day)
    assert out_row["hour_sin"].values[0] == pytest.approx(out_next["hour_sin"].values[0], abs=1e-9)
    assert out_row["hour_cos"].values[0] == pytest.approx(out_next["hour_cos"].values[0], abs=1e-9)


def test_amount_percentile_is_fit_on_train_only():
    train_df = make_synthetic_df(n=200, seed=1)
    test_df = make_synthetic_df(n=50, seed=2)
    fe = FraudFeatureEngineer().fit(train_df)

    # A test-set amount far larger than anything in train should get a
    # percentile at (or very near) 1.0, since it's computed against the
    # *train* distribution, not recomputed on the test set itself.
    huge_amount_row = test_df.iloc[[0]].copy()
    huge_amount_row["Amount"] = train_df["Amount"].max() * 100
    out = fe.transform(huge_amount_row)
    assert out["amount_percentile"].values[0] == pytest.approx(1.0, abs=1e-6)


def test_amount_log_matches_log1p():
    df = make_synthetic_df()
    fe = FraudFeatureEngineer().fit(df)
    out = fe.transform(df)
    assert np.allclose(out["amount_log"].values, np.log1p(df["Amount"].values))


def test_pca_norm_matches_manual_l2_norm():
    df = make_synthetic_df(n=10)
    fe = FraudFeatureEngineer().fit(df)
    out = fe.transform(df)
    expected = np.linalg.norm(df[PCA_COLUMNS].to_numpy(), axis=1)
    assert np.allclose(out["pca_norm"].values, expected)


def test_feature_columns_list_matches_transform_output():
    df = make_synthetic_df()
    fe = FraudFeatureEngineer().fit(df)
    out = fe.transform(df)
    for col in fe.feature_columns():
        assert col in out.columns
