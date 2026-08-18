"""
SHAP-based interpretability for the chosen fraud model.

Why this matters specifically in fraud/BFSI contexts (not just "nice to
have"): if a transaction gets blocked or a customer gets flagged, both the
business and (increasingly) regulators expect an answer to "why did the
model decide this?" A tree ensemble's raw feature importances only tell you
which features mattered *on average across the whole dataset* -- SHAP
additionally gives a *per-transaction* explanation: for this one flagged
transaction, which features pushed the score up and which pushed it down,
and by how much. That's the difference between "Amount and V14 matter" and
"this specific transaction was flagged mainly because of an unusually high
Amount combined with an atypical V14 value."
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
import shap


@dataclass
class ShapResult:
    explainer: object
    shap_values: np.ndarray  # (n_samples, n_features)
    expected_value: float
    feature_names: List[str]
    X: pd.DataFrame

    def global_importance(self) -> pd.Series:
        """Mean absolute SHAP value per feature, descending -- the global
        (dataset-wide) feature importance ranking."""
        mean_abs = np.abs(self.shap_values).mean(axis=0)
        return pd.Series(mean_abs, index=self.feature_names).sort_values(ascending=False)

    def explain_row(self, row_idx: int, top_k: int = 8) -> pd.DataFrame:
        """Per-transaction explanation: the top_k features that pushed this
        specific prediction up or down, with their SHAP contribution and
        actual feature value."""
        contributions = pd.Series(self.shap_values[row_idx], index=self.feature_names)
        contributions = contributions.reindex(contributions.abs().sort_values(ascending=False).index)
        top = contributions.head(top_k)
        return pd.DataFrame(
            {
                "feature": top.index,
                "value": [self.X.iloc[row_idx][f] for f in top.index],
                "shap_contribution": top.values,
            }
        ).reset_index(drop=True)


def compute_shap_values(tree_model, X: pd.DataFrame, max_samples: int = 5000) -> ShapResult:
    """Compute SHAP values for a tree-based model (XGBoost/LightGBM) using the
    fast, exact TreeExplainer. `max_samples` caps the background/explain set
    size purely to keep runtime reasonable for a demo -- SHAP's TreeExplainer
    is exact (not sampling-approximated) for the rows it's given, this just
    controls how many rows we explain.
    """
    if len(X) > max_samples:
        X = X.sample(n=max_samples, random_state=42)

    explainer = shap.TreeExplainer(tree_model)
    raw_shap = explainer.shap_values(X)

    # Some tree explainer / model combinations return a list per class or a
    # 3D array; normalize to a single (n_samples, n_features) array for the
    # positive ("fraud") class.
    if isinstance(raw_shap, list):
        shap_values = raw_shap[1]
    elif raw_shap.ndim == 3:
        shap_values = raw_shap[:, :, 1]
    else:
        shap_values = raw_shap

    expected_value = explainer.expected_value
    if isinstance(expected_value, (list, np.ndarray)):
        expected_value = expected_value[1] if len(np.atleast_1d(expected_value)) > 1 else float(np.atleast_1d(expected_value)[0])

    return ShapResult(
        explainer=explainer,
        shap_values=shap_values,
        expected_value=float(expected_value),
        feature_names=list(X.columns),
        X=X.reset_index(drop=True),
    )
