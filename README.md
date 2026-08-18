# Credit Card Fraud Detection

An applied data science project on real, anonymized European credit card transactions:
proper time-based validation, feature engineering, a three-way model comparison (logistic
regression, XGBoost, LightGBM), evaluation metrics chosen specifically for extreme class
imbalance, and SHAP-based interpretability so individual fraud flags can be explained, not
just predicted. The trained model is also served as a real API and packaged with Docker, so
this isn't just a notebook -- it's something that actually runs. Built to demonstrate general
Data Scientist skills with a BFSI (banking/fintech) flavor.

<p align="center"><img src="assets/model_comparison.png" width="800" alt="Model comparison: precision-recall curves and PR-AUC/ROC-AUC by model"></p>

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(Kaggle, dataset by Machine Learning Group - ULB): 284,807 transactions made by European
cardholders over two days in September 2013, of which 492 (0.17%) are fraudulent.
Features `V1`-`V28` are PCA components computed by the original authors to anonymize the
underlying transaction fields; only `Time` (seconds since the first transaction) and
`Amount` are in their raw form.

The raw CSV isn't included in this repo (150MB, and Kaggle's terms ask that you download it
yourself rather than have it redistributed) -- see **Setup** below.

## Results

Evaluated on a held-out test set that is strictly *later in time* than anything the models
were trained on (see **Methodology**):

| Model | Average Precision (PR-AUC) | ROC-AUC | Precision @ best F1 | Recall @ best F1 | F1 |
|---|---|---|---|---|---|
| Logistic Regression | **0.776** | 0.975 | 0.929 | 0.750 | 0.830 |
| XGBoost | 0.758 | **0.982** | **1.000** | 0.692 | 0.818 |
| LightGBM | 0.655 | 0.949 | 0.783 | 0.692 | 0.735 |

*(Regenerate this table with your own run via `notebooks/demo.ipynb` -- these are the actual
numbers from the run used to build this repo.)*

**Honest finding:** the logistic regression baseline is competitive with, and by Average
Precision slightly ahead of, both gradient-boosted tree models. This is a real result, not a
bug -- reported as-is rather than cherry-picking a metric where the "fancier" model wins. On
this particular dataset, the fraud signal sits close to linearly separable in the given PCA
feature space, so a well-regularized linear model does very well. On raw, non-PCA-transformed
transaction data, tree ensembles typically pull further ahead by capturing nonlinear feature
interactions a linear model can't -- worth stating explicitly since it's a genuine limitation
of drawing conclusions from this one (already-transformed) dataset.

<p align="center"><img src="assets/shap_summary.png" width="600" alt="SHAP global feature importance"></p>

SHAP confirms the model leans on stable, sensible signals -- and notably, two of the
engineered features (`pca_norm`, the L2 norm across the anonymized PCA components; and
`hour_sin`, cyclical time-of-day) land in the top 10 most important features by mean |SHAP
value|, ahead of most of the original 28 PCA components. That's a concrete result showing
the feature engineering added real signal, not just extra columns.

## Methodology

**Time-based split, not random.** In production, a fraud model is trained on past
transactions and scores future ones. A random split would let the model implicitly benefit
from information that, chronologically, comes after some test transactions -- which never
happens in deployment and can flatter offline metrics. So the split here is strict: earliest
70% of transactions for training, the next 15% for validation (used for early stopping), and
the most recent 15% held out untouched as the test set.

**Feature engineering**, fit on the training split only (see `src/features/engineering.py`):
- Cyclical time-of-day encoding (`hour_sin`, `hour_cos`) from the `Time` field.
- `Amount` log-transform (heavily right-skewed) and a percentile rank against the *training*
  distribution specifically, so no information from validation/test leaks into the lookup.
- `pca_norm`: the L2 norm across the anonymized `V1`-`V28` components, as an aggregate
  "how unusual is this transaction's overall profile" signal that doesn't require any
  individual PCA component to be interpretable.

Honest constraint: because `V1`-`V28` are already anonymized PCA components and there's no
card/account identifier in this dataset, per-account spending-velocity features (e.g. "5
transactions in the last 10 minutes") -- a staple of real fraud feature engineering -- aren't
constructible here. This is a known, discussed limitation of this specific public dataset.

**Class imbalance** (fraud is ~0.17% of transactions) is handled via each model's native
class-weighting (`class_weight="balanced"` for logistic regression, `scale_pos_weight` for
XGBoost/LightGBM), not by resampling (e.g. SMOTE). This reweights the training loss rather
than fabricating synthetic transactions, and leaves validation/test exactly as they'd look
in production.

**Evaluation metrics** are chosen for imbalance, not plain accuracy (which would be ~99.8%
for a model that never flags anything). Average Precision (PR-AUC) is the primary ranking
metric since it isn't dominated by the huge true-negative count the way ROC-AUC can be;
precision/recall/F1 are also reported at each model's best-F1 threshold, with the caveat that
a real deployment threshold is a business decision (cost of a missed fraud vs. cost of
blocking a genuine customer), not just whichever number looks best offline.

**Interpretability**: SHAP `TreeExplainer` on the XGBoost model (the black-box model in this
comparison -- logistic regression is already interpretable via its coefficients). This gives
both a global feature-importance ranking and per-transaction explanations: for one specific
flagged transaction, which features pushed the score toward "fraud" and by how much. That
per-decision explainability is what a real fraud team (or a regulator) would actually ask
for, not just "the model is 92% accurate."

## Setup

```bash
cd fraud-detection
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the dataset from
[kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(free Kaggle account required) and place `creditcard.csv` in `data/creditcard.csv`.

Run the tests (fast, use small synthetic data -- no dataset download required):
```bash
pytest -q
```

Run the full pipeline:
```bash
jupyter notebook notebooks/demo.ipynb
```

## Deployment: FastAPI + Docker

Beyond the notebook, the trained model is also served as a real API -- `POST` a
transaction's fields, get back a fraud probability, a flag, and the decision threshold used.
A pretrained model artifact (`models/fraud_model.joblib`, ~2MB) ships in the repo and image,
so the API works out of the box without needing the dataset at deploy time.

**Run locally without Docker:**
```bash
uvicorn src.api.app:app --reload
```

**Run with Docker:**
```bash
docker build -t fraud-detection-api .
docker run -p 8000:8000 fraud-detection-api
```

**Call it:**
```bash
curl http://localhost:8000/health
# {"status":"ok","model_loaded":true}

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Time": 406.0, "Amount": 0.0, "V1": -2.31, "V2": 1.95, "V3": -1.61, "V4": 4.00, "V5": -0.52, "V6": -1.43, "V7": -2.54, "V8": 1.39, "V9": -2.77, "V10": -2.77, "V11": 3.20, "V12": -2.90, "V13": -0.60, "V14": -4.29, "V15": 0.39, "V16": -1.14, "V17": -2.83, "V18": -0.02, "V19": 0.42, "V20": 0.13, "V21": 0.52, "V22": -0.03, "V23": -0.47, "V24": 0.32, "V25": 0.04, "V26": 0.18, "V27": 0.26, "V28": -0.14}'
# {"fraud_probability":0.999,"is_fraud":true,"decision_threshold":0.995,"model_name":"xgboost"}
```
*(That example is a real fraud transaction from the dataset's test split -- verified working
end-to-end against the actual trained model while building this repo, not a hypothetical.)*

To retrain and re-export the model yourself (e.g. after changing features or data):
```bash
python scripts/train_and_export.py --data data/creditcard.csv --out models/fraud_model.joblib
```

## Repo layout

```
src/
  data/loader.py               load + strictly time-ordered train/val/test split
  features/engineering.py      time-of-day, amount, and PCA-aggregate feature engineering
  models/train.py              logistic regression / XGBoost / LightGBM training, class-weighted
  models/persist.py            save/load the trained model + fitted feature engineer as one artifact
  evaluation/metrics.py        Average Precision, ROC-AUC, threshold sweep for imbalanced classification
  evaluation/plots.py          PR-curve, model comparison, confusion matrix plots
  interpretability/shap_analysis.py   global + per-transaction SHAP explanations
  api/app.py                   FastAPI service: /predict and /health endpoints
scripts/train_and_export.py    trains XGBoost on the full split, saves models/fraud_model.joblib
notebooks/demo.ipynb           end-to-end run with real results (already executed, viewable on GitHub)
tests/                         unit tests against synthetic data (no dataset required)
assets/                        saved plots referenced in this README
models/fraud_model.joblib      pretrained model artifact (ships in repo + Docker image)
Dockerfile                     containerizes the FastAPI service
```

## Limitations

- `V1`-`V28` being pre-anonymized PCA components caps how far feature engineering can go
  here (no raw merchant/location fields, no account ID for velocity features) -- discussed
  above rather than glossed over.
- The dataset spans only two days, so no month/seasonality patterns can be learned or
  evaluated.
- Class-weighting was used for imbalance rather than a resampling comparison (e.g. SMOTE);
  worth trying as a follow-up to see whether it changes the ranking.
- The reported threshold-based metrics use a single best-F1 threshold per model; a real
  deployment would tune this against an explicit cost matrix (false-negative fraud loss vs.
  false-positive customer friction), which isn't available for this public dataset.

## Talking points for interviews / resume

- "Built a fraud detection pipeline on real transaction data with a strictly time-ordered
  train/val/test split to avoid the lookahead bias a random split would introduce."
- "Compared logistic regression, XGBoost, and LightGBM under class-weighted imbalance
  handling, evaluated with Average Precision rather than accuracy given a 0.17% positive
  rate, and reported an honest result where the simpler linear model was competitive with
  the tree ensembles -- rather than cherry-picking a metric to make a 'fancier' model win."
- "Used SHAP to provide both global feature importance and per-transaction explanations,
  the kind of explainability a real fraud/risk team needs to justify individual decisions."
- "Packaged the trained model as a FastAPI service with input validation and a Dockerfile,
  so the model is deployable, not just demonstrated in a notebook."
