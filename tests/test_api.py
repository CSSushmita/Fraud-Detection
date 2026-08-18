"""
Tests for the FastAPI prediction service, using a small model trained on
synthetic data (not the full Kaggle dataset) so these run fast and don't
require the dataset to be present.
"""
import importlib

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.features.engineering import FraudFeatureEngineer, PCA_COLUMNS
from src.models.persist import FraudModelArtifact, save_artifact
from src.models.train import train_xgboost


def make_synthetic_df(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({col: rng.normal(size=n) for col in PCA_COLUMNS})
    df["Time"] = np.sort(rng.uniform(0, 172792, size=n))
    df["Amount"] = rng.exponential(scale=50, size=n)
    df["Class"] = (rng.random(n) < 0.1).astype(int)
    return df


@pytest.fixture
def client(tmp_path, monkeypatch):
    df = make_synthetic_df()
    fe = FraudFeatureEngineer().fit(df)
    feat = fe.transform(df)
    feature_cols = fe.feature_columns()
    X, y = feat[feature_cols], feat["Class"]

    trained = train_xgboost(X, y, X, y)  # small synthetic set reused as its own val split
    artifact = FraudModelArtifact(
        model=trained.model,
        feature_engineer=fe,
        feature_columns=feature_cols,
        decision_threshold=0.5,
        model_name="xgboost",
    )
    model_path = tmp_path / "model.joblib"
    save_artifact(artifact, str(model_path))

    monkeypatch.setenv("FRAUD_MODEL_PATH", str(model_path))

    # Reload the app module *after* the env var is set, so it picks up this
    # test's model path rather than the module-level default.
    import src.api.app as app_module
    importlib.reload(app_module)

    with TestClient(app_module.app) as test_client:
        yield test_client


def _valid_payload(**overrides):
    payload = {"Time": 1000.0, "Amount": 50.0}
    payload.update({col: 0.0 for col in PCA_COLUMNS})
    payload.update(overrides)
    return payload


def test_health_reports_model_loaded(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_returns_valid_response_shape(client):
    resp = client.post("/predict", json=_valid_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert isinstance(body["is_fraud"], bool)
    assert body["model_name"] == "xgboost"
    assert body["decision_threshold"] == pytest.approx(0.5)


def test_predict_missing_required_field_returns_422(client):
    payload = {"Time": 1000.0}  # missing Amount and all V1-V28 fields
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_negative_amount_rejected(client):
    resp = client.post("/predict", json=_valid_payload(Amount=-5.0))
    assert resp.status_code == 422


def test_predict_is_deterministic_for_same_input(client):
    payload = _valid_payload(Amount=123.45, V4=2.5, V14=-3.1)
    r1 = client.post("/predict", json=payload).json()
    r2 = client.post("/predict", json=payload).json()
    assert r1["fraud_probability"] == pytest.approx(r2["fraud_probability"])
