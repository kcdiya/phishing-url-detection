"""
FastAPI microservice exposing the trained hybrid phishing detector
(Sec "Manage system deployment and integration" of the project
specification): /predict, /predict_batch, /health, /metrics.

Run:
    uvicorn api.main:app --reload --port 8000
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.data.tokenizer import CharTokenizer
from src.features.lexical_features import extract_features as lexical_features
from src.models.autoencoder import reconstruction_error
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("api")

app = FastAPI(
    title="Phishing URL Detection API",
    description="Hybrid CNN + Convolutional Autoencoder + GA-selected ensemble phishing detector.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8001",
        "http://127.0.0.1:8001",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost",
        "http://127.0.0.1",
        "null",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATE = {}


class PredictRequest(BaseModel):
    url: str = Field(..., examples=["http://paypal-verify-account.tk/login.php"])


class PredictBatchRequest(BaseModel):
    urls: list[str]


class PredictResponse(BaseModel):
    url: str
    is_phishing: bool
    phishing_probability: float
    anomaly_score: float
    latency_ms: float


@app.on_event("startup")
def load_artifacts():
    cfg = load_config()
    models_dir = Path(cfg["paths"]["saved_models_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    max_len = cfg["data"]["max_url_length"]

    logger.info("Loading model artefacts...")
    _STATE["cfg"] = cfg
    _STATE["tokenizer"] = CharTokenizer.load(str(processed_dir / "vocab.json"), max_len)
    _STATE["feature_extractor"] = tf.keras.models.load_model(models_dir / "multiscale_feature_extractor.keras")
    _STATE["autoencoder"] = tf.keras.models.load_model(models_dir / "cae.keras")
    _STATE["embedding_layer"] = _STATE["autoencoder"].get_layer("char_embedding")
    _STATE["bundle"] = joblib.load(models_dir / "ensemble_bundle.joblib")
    _STATE["ready"] = True
    logger.info("Model artefacts loaded successfully.")


def _predict_one(url: str) -> PredictResponse:
    t0 = time.perf_counter()
    tokenizer = _STATE["tokenizer"]
    tokens = tokenizer.transform([url])
    cnn_feat = _STATE["feature_extractor"].predict(tokens, verbose=0)
    cae_score = reconstruction_error(_STATE["autoencoder"], _STATE["embedding_layer"], tokens)
    lex_feat = np.array([list(lexical_features(url).values())])
    proba = float(_STATE["bundle"].predict_proba(cnn_feat, cae_score, lex_feat)[0])
    latency_ms = (time.perf_counter() - t0) * 1000
    return PredictResponse(
        url=url, is_phishing=proba >= 0.5, phishing_probability=proba,
        anomaly_score=float(cae_score[0]), latency_ms=latency_ms,
    )


@app.get("/health")
def health():
    ready = _STATE.get("ready", False)
    return {"status": "ok" if ready else "loading", "model_loaded": ready}


@app.get("/metrics")
def metrics():
    """Surfaces the last offline evaluation results computed by
    src/evaluation/evaluate.py, if present."""
    cfg = _STATE.get("cfg") or load_config()
    metrics_path = Path(cfg["paths"]["metrics_dir"]) / "model_comparison.csv"
    if not metrics_path.exists():
        return {"detail": "No evaluation metrics found yet. Run src/evaluation/evaluate.py."}
    import pandas as pd

    df = pd.read_csv(metrics_path, index_col=0)
    return df.to_dict(orient="index")


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not _STATE.get("ready"):
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    if not req.url or len(req.url) < 4:
        raise HTTPException(status_code=400, detail="Invalid URL")
    return _predict_one(req.url)


@app.post("/predict_batch", response_model=list[PredictResponse])
def predict_batch(req: PredictBatchRequest):
    if not _STATE.get("ready"):
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    if len(req.urls) == 0:
        raise HTTPException(status_code=400, detail="No URLs supplied")
    if len(req.urls) > 5000:
        raise HTTPException(status_code=400, detail="Batch too large (max 5000)")
    return [_predict_one(u) for u in req.urls]
