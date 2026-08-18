# Credit Card Fraud Detection API
#
# Build:  docker build -t fraud-detection-api .
# Run:    docker run -p 8000:8000 fraud-detection-api
# Then:   curl http://localhost:8000/health
#
# A pretrained model artifact (models/fraud_model.joblib, ~2MB -- a trained
# model, not the raw dataset, so it's fine to ship) is bundled into the image
# by default, so the API works immediately without requiring the Kaggle
# dataset at deploy time. To serve a freshly retrained model instead, run
# `python scripts/train_and_export.py` locally first (after placing
# data/creditcard.csv yourself) and rebuild the image, or mount an updated
# models/ directory over the one baked into the image -- see the README's
# Deployment section.

FROM python:3.11-slim

WORKDIR /app

# Install dependencies first so Docker can cache this layer across rebuilds
# that only change application code.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY models/ ./models/

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
