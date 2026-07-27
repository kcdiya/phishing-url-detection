"""
Trains the three classical/simple baselines used throughout the evaluation
(Sec 3.5 / evaluation Sec 4.3): Random Forest, SVM (RBF) and a standard DNN,
all on the lexical feature set produced by src/features/lexical_features.py.

Run:
    python src/training/train_baselines.py
Outputs:
    saved_models/random_forest.joblib
    saved_models/svm.joblib
    saved_models/dnn.keras
    results/metrics/baseline_training_summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

from src.models.baselines import build_dnn, build_random_forest, build_svm, compile_dnn
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger("train_baselines")


def load_lexical_split(processed_dir: Path, split: str):
    df = pd.read_csv(processed_dir / f"{split}_lexical.csv")
    y = df["label"].values
    X = df.drop(columns=["label"]).values
    return X, y


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    models_dir = Path(cfg["paths"]["saved_models_dir"])
    metrics_dir = Path(cfg["paths"]["metrics_dir"])

    X_train, y_train = load_lexical_split(processed_dir, "train")
    X_val, y_val = load_lexical_split(processed_dir, "val")

    scaler = StandardScaler().fit(X_train)
    X_train_s, X_val_s = scaler.transform(X_train), scaler.transform(X_val)
    joblib.dump(scaler, models_dir / "lexical_scaler.joblib")

    summary = {}

    # --- Random Forest ---
    logger.info("Training Random Forest...")
    rf_cfg = cfg["baselines"]["random_forest"]
    rf = build_random_forest(rf_cfg["n_estimators"], rf_cfg["max_depth"], cfg["seed"])
    rf.fit(X_train, y_train)  # tree models don't need scaling
    joblib.dump(rf, models_dir / "random_forest.joblib")
    summary["random_forest"] = {"val_accuracy": float(rf.score(X_val, y_val))}
    logger.info(f"RF val accuracy: {summary['random_forest']['val_accuracy']:.4f}")

    # --- SVM ---
    logger.info("Training SVM (RBF)...")
    svm_cfg = cfg["baselines"]["svm"]
    svm = build_svm(svm_cfg["kernel"], svm_cfg["C"], svm_cfg["gamma"], cfg["seed"])
    svm.fit(X_train_s, y_train)
    joblib.dump(svm, models_dir / "svm.joblib")
    summary["svm"] = {"val_accuracy": float(svm.score(X_val_s, y_val))}
    logger.info(f"SVM val accuracy: {summary['svm']['val_accuracy']:.4f}")

    # --- DNN ---
    logger.info("Training standard DNN...")
    dnn_cfg = cfg["baselines"]["dnn"]
    dnn = build_dnn(X_train.shape[1], dnn_cfg["hidden_units"], dnn_cfg["dropout"])
    dnn = compile_dnn(dnn, dnn_cfg["learning_rate"])
    callbacks = [tf.keras.callbacks.EarlyStopping(patience=dnn_cfg["patience"], restore_best_weights=True)]
    history = dnn.fit(
        X_train_s, y_train,
        validation_data=(X_val_s, y_val),
        epochs=dnn_cfg["epochs"], batch_size=dnn_cfg["batch_size"],
        callbacks=callbacks, verbose=2,
    )
    dnn.save(models_dir / "dnn.keras")
    val_acc = max(history.history["val_accuracy"])
    summary["dnn"] = {"val_accuracy": float(val_acc)}
    logger.info(f"DNN best val accuracy: {val_acc:.4f}")

    with open(metrics_dir / "baseline_training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Summary saved -> {metrics_dir / 'baseline_training_summary.json'}")


if __name__ == "__main__":
    main()
