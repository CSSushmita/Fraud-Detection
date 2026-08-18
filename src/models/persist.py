"""
Save/load the trained model + fitted feature engineer as a single artifact, so
the API service can load a ready-to-use model at startup instead of retraining
on every boot.

We bundle the model, the fitted `FraudFeatureEngineer` (which holds the
train-set statistics used for feature engineering, e.g. the amount-percentile
lookup), the feature column order, and the chosen decision threshold together
in one file -- this avoids a common deployment bug where the API accidentally
uses a different feature order, a differently-fitted feature engineer, or an
inconsistent threshold from what was actually evaluated offline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import joblib

from src.features.engineering import FraudFeatureEngineer


@dataclass
class FraudModelArtifact:
    model: object
    feature_engineer: FraudFeatureEngineer
    feature_columns: List[str]
    decision_threshold: float
    model_name: str


def save_artifact(artifact: FraudModelArtifact, path: str) -> None:
    joblib.dump(artifact, path)


def load_artifact(path: str) -> FraudModelArtifact:
    return joblib.load(path)
