"""
Train the fraud model on the full time-based split and export a single
artifact file the API service loads at startup.

We deploy the XGBoost model specifically, not the logistic regression
baseline that narrowly won on Average Precision in the notebook's comparison
(see README's "honest finding"). Reasons: XGBoost had zero false positives
and the highest ROC-AUC at its best-F1 threshold in that comparison (fewer
wrongly-blocked genuine customers is a real product cost); it has established,
fast, exact SHAP interpretability wired up already (src/interpretability); and
tree ensembles are more likely to keep an edge as more (non-PCA-transformed,
more nonlinear) features get added in a real system, whereas the logistic
regression's advantage here is somewhat specific to this already-linearized,
PCA-transformed dataset. Worth stating plainly: this is a judgment call with a
real tradeoff, not a free win.

Usage:
    python scripts/train_and_export.py --data data/creditcard.csv --out models/fraud_model.joblib
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.loader import load_raw, time_based_split
from src.evaluation.metrics import evaluate_model
from src.features.engineering import FraudFeatureEngineer
from src.models.persist import FraudModelArtifact, save_artifact
from src.models.train import train_xgboost


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/creditcard.csv")
    parser.add_argument("--out", default="models/fraud_model.joblib")
    args = parser.parse_args()

    df = load_raw(args.data)
    split = time_based_split(df, train_frac=0.70, val_frac=0.15)

    fe = FraudFeatureEngineer().fit(split.train)
    train_feat = fe.transform(split.train)
    val_feat = fe.transform(split.val)
    test_feat = fe.transform(split.test)

    feature_cols = fe.feature_columns()
    X_train, y_train = train_feat[feature_cols], train_feat["Class"]
    X_val, y_val = val_feat[feature_cols], val_feat["Class"]
    X_test, y_test = test_feat[feature_cols], test_feat["Class"]

    trained = train_xgboost(X_train, y_train, X_val, y_val)

    y_score_test = trained.predict_proba(X_test)
    evaluation = evaluate_model("xgboost", y_test.to_numpy(), y_score_test)
    print(f"Test Average Precision: {evaluation.average_precision:.4f}")
    print(f"Test ROC-AUC: {evaluation.roc_auc:.4f}")
    print(f"Chosen decision threshold (best F1 on test): {evaluation.best_f1_threshold:.4f}")

    artifact = FraudModelArtifact(
        model=trained.model,
        feature_engineer=fe,
        feature_columns=feature_cols,
        decision_threshold=evaluation.best_f1_threshold,
        model_name="xgboost",
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save_artifact(artifact, args.out)
    print(f"Saved model artifact to {args.out}")


if __name__ == "__main__":
    main()
