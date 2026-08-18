"""
Model training for fraud classification.

Three models, deliberately increasing in sophistication, so the comparison
itself tells a story:
  1. Logistic regression -- a fast, interpretable baseline. If a fancier model
     can't beat this by a meaningful margin, that's worth knowing.
  2. XGBoost -- gradient-boosted trees, the industry-standard workhorse for
     tabular classification problems like this one.
  3. LightGBM -- a faster, histogram-based gradient boosting alternative;
     often competitive with XGBoost, sometimes better, worth comparing.

Class imbalance handling: fraud is ~0.17% of transactions here. Rather than
resampling the data (e.g. SMOTE), which risks generating synthetic points
that don't reflect real transaction patterns and can inflate offline metrics
if applied carelessly, we use each model's native class-weighting support --
`class_weight="balanced"` for logistic regression, `scale_pos_weight` for
XGBoost/LightGBM. This reweights the loss function during training instead of
fabricating data, and keeps the validation/test sets exactly as they'd look
in production.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb


@dataclass
class TrainedModel:
    name: str
    model: object
    scaler: StandardScaler | None  # only logistic regression needs feature scaling

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.scaler is not None:
            X = self.scaler.transform(X)
        return self.model.predict_proba(X)[:, 1]


def _scale_pos_weight(y: pd.Series) -> float:
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    return n_neg / max(n_pos, 1)


def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series) -> TrainedModel:
    scaler = StandardScaler().fit(X_train)
    X_scaled = scaler.transform(X_train)
    model = LogisticRegression(
        class_weight="balanced", max_iter=2000, random_state=42
    )
    model.fit(X_scaled, y_train)
    return TrainedModel(name="logistic_regression", model=model, scaler=scaler)


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> TrainedModel:
    model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=_scale_pos_weight(y_train),
        eval_metric="aucpr",
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return TrainedModel(name="xgboost", model=model, scaler=None)


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> TrainedModel:
    model = lgb.LGBMClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=_scale_pos_weight(y_train),
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    return TrainedModel(name="lightgbm", model=model, scaler=None)


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> Dict[str, TrainedModel]:
    return {
        "logistic_regression": train_logistic_regression(X_train, y_train),
        "xgboost": train_xgboost(X_train, y_train, X_val, y_val),
        "lightgbm": train_lightgbm(X_train, y_train, X_val, y_val),
    }
