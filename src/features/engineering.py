"""
Feature engineering for the credit-card-fraud dataset.

Honest caveat up front: V1-V28 are already PCA components computed by the
original dataset authors, specifically to anonymize the underlying raw
transaction fields (merchant, location, card details, etc.) and to remove the
need to share those confidential fields. That means two things for this
project: (1) we can't build the richer "raw transaction" features you'd have
in a real fraud stack -- there's no card/account ID here, so per-account
spending-velocity features ("5 transactions in 10 minutes") aren't
constructible from this dataset; and (2) the PCA columns themselves aren't
individually interpretable ("V14" doesn't mean anything business-wise).

Given that, the engineering here focuses on what *is* legitimately derivable:
time-of-day patterns (fraud tends to cluster at certain hours), the raw
`Amount` field (heavily right-skewed, so we log-transform and rank it), and a
derived aggregate over the anonymized PCA features (their L2 norm) that
captures "how unusual is this transaction's overall PCA profile" without
requiring the individual components to be interpretable.

All statistics used for engineering (e.g. the Amount percentile lookup) are
fit on the training split only, then applied unchanged to validation/test --
fitting on the full dataset before splitting would leak information from the
future into the past, which is exactly the mistake a time-based split is
meant to prevent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]


@dataclass
class FraudFeatureEngineer:
    """Stateful feature engineer: call `fit` on the training split once, then
    `transform` on train/val/test consistently."""

    _train_amount_sorted: np.ndarray = field(default=None, repr=False)
    is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> "FraudFeatureEngineer":
        self._train_amount_sorted = np.sort(train_df["Amount"].to_numpy())
        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("Call fit() on the training split before transform().")

        out = df.copy()

        # --- Time-of-day features ---
        # `Time` is seconds elapsed since the first transaction in the dataset,
        # spanning ~2 days. Reduce to a within-day clock time, then encode
        # cyclically (sin/cos) so that e.g. 23:59 and 00:01 are numerically
        # close, unlike a raw 0-24 hour value.
        seconds_in_day = 24 * 3600
        hour_of_day = (out["Time"] % seconds_in_day) / 3600.0
        out["hour_sin"] = np.sin(2 * np.pi * hour_of_day / 24.0)
        out["hour_cos"] = np.cos(2 * np.pi * hour_of_day / 24.0)

        # --- Amount features ---
        # Amount is heavily right-skewed (many small transactions, a long tail
        # of large ones); log1p compresses that tail for models sensitive to
        # feature scale (e.g. logistic regression).
        out["amount_log"] = np.log1p(out["Amount"])
        # Percentile rank of this transaction's amount *within the training
        # distribution* -- fit once on train, applied identically everywhere,
        # so no information from val/test leaks into the lookup.
        out["amount_percentile"] = np.searchsorted(
            self._train_amount_sorted, out["Amount"].to_numpy(), side="right"
        ) / len(self._train_amount_sorted)

        # --- Aggregate PCA-profile feature ---
        # L2 norm across the anonymized V1-V28 components: a single summary of
        # "how far this transaction's PCA profile sits from the origin,"
        # without needing any individual component to be interpretable.
        out["pca_norm"] = np.linalg.norm(out[PCA_COLUMNS].to_numpy(), axis=1)

        return out

    def feature_columns(self) -> List[str]:
        return PCA_COLUMNS + [
            "amount_log",
            "amount_percentile",
            "hour_sin",
            "hour_cos",
            "pca_norm",
        ]
