"""
FastAPI service that serves the trained fraud model.

This turns the notebook's trained model into something an actual system could
call: send it a transaction's fields, get back a fraud probability and a
flag decision. The model artifact (trained model + fitted feature engineer +
feature order + decision threshold) is loaded once at startup, not per
request, and the exact same `FraudFeatureEngineer` code used in training is
reused here -- so a request is guaranteed to be featurized identically to how
the model was trained and evaluated, which is a common source of silent
train/serve skew bugs in real deployments.

Run locally:
    uvicorn src.api.app:app --reload

Or via Docker -- see Dockerfile and the README's Deployment section.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.persist import FraudModelArtifact, load_artifact

MODEL_PATH = os.environ.get("FRAUD_MODEL_PATH", "models/fraud_model.joblib")

_artifact: FraudModelArtifact | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _artifact
    if os.path.exists(MODEL_PATH):
        _artifact = load_artifact(MODEL_PATH)
    else:
        # Don't crash startup -- /predict will 503 with a clear message until
        # a model has been trained and exported.
        _artifact = None
    yield


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Scores a transaction's fraud probability using a model trained on the "
    "Kaggle/ULB Credit Card Fraud Detection dataset.",
    version="1.0.0",
    lifespan=lifespan,
)


class Transaction(BaseModel):
    """One transaction's raw fields, matching the dataset's schema."""

    Time: float = Field(..., description="Seconds elapsed since the first transaction in the dataset")
    Amount: float = Field(..., ge=0, description="Transaction amount")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float


class FraudPrediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    decision_threshold: float
    model_name: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _artifact is not None}


@app.post("/predict", response_model=FraudPrediction)
def predict(transaction: Transaction) -> FraudPrediction:
    if _artifact is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded. Expected artifact at '{MODEL_PATH}' -- "
            "run scripts/train_and_export.py first.",
        )

    row = pd.DataFrame([transaction.model_dump()])
    row["Class"] = 0  # placeholder; feature engineer doesn't use the label, but keeps schema consistent
    features = _artifact.feature_engineer.transform(row)
    X = features[_artifact.feature_columns]

    proba = float(_artifact.model.predict_proba(X)[:, 1][0])
    is_fraud = proba >= _artifact.decision_threshold

    return FraudPrediction(
        fraud_probability=proba,
        is_fraud=is_fraud,
        decision_threshold=_artifact.decision_threshold,
        model_name=_artifact.model_name,
    )
