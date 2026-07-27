"""
Trains the final ensemble meta-classifier on the GA-selected, weighted
feature subset (Sec 3 "Phase 3"), then applies INT8 quantisation to the CNN
feature extractor for deployment. Optionally runs an EWC fine-tuning stage
(Sec 3 "Phase 4") with --ewc.

Run:
    python src/training/train_ensemble.py
    python src/training/train_ensemble.py --ewc     # also runs EWC adaptation demo
Outputs:
    saved_models/ensemble_bundle.joblib      (full inference bundle for the API)
    saved_models/multiscale_feature_extractor_int8.tflite
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

from src.data.tokenizer import CharTokenizer
from src.models.autoencoder import reconstruction_error
from src.models.ensemble import EnsembleBundle, build_meta_classifier
from src.models.ewc import EWC
from src.models.quantization import quantize_keras_model_to_int8_tflite
from src.training.run_ga_selection import extract_all_features
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger("train_ensemble")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ewc", action="store_true", help="Run optional EWC continual-learning demo after training")
    args = parser.parse_args()

    cfg = load_config()
    set_global_seed(cfg["seed"])
    models_dir = Path(cfg["paths"]["saved_models_dir"])
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    max_len = cfg["data"]["max_url_length"]

    tokenizer = CharTokenizer.load(str(processed_dir / "vocab.json"), max_len)
    feature_extractor = tf.keras.models.load_model(models_dir / "multiscale_feature_extractor.keras")
    autoencoder = tf.keras.models.load_model(models_dir / "cae.keras")
    embedding_layer = autoencoder.get_layer("char_embedding")

    with open(metrics_dir / "ga_selected_features.json") as f:
        ga_result = json.load(f)
    selected_indices = np.array(ga_result["selected_indices"])

    ens_cfg = cfg["ensemble"]

    def build_scaled_blocks(split):
        cnn_feat, cae_scores, lex_feat, y = extract_all_features(
            cfg, split, tokenizer, feature_extractor, autoencoder, embedding_layer
        )
        return cnn_feat, cae_scores, lex_feat, y

    logger.info("Extracting train features...")
    cnn_train, cae_train, lex_train, y_train = build_scaled_blocks("train")
    logger.info("Extracting validation features...")
    cnn_val, cae_val, lex_val, y_val = build_scaled_blocks("val")

    scalers = {
        "cnn": StandardScaler().fit(cnn_train),
        "cae": StandardScaler().fit(cae_train.reshape(-1, 1)),
        "lexical": StandardScaler().fit(lex_train),
    }

    def weighted_concat(cnn_f, cae_f, lex_f):
        cnn_s = scalers["cnn"].transform(cnn_f) * ens_cfg["cnn_weight"]
        cae_s = scalers["cae"].transform(cae_f.reshape(-1, 1)) * ens_cfg["cae_weight"]
        lex_s = scalers["lexical"].transform(lex_f) * ens_cfg["lexical_weight"]
        return np.concatenate([cnn_s, cae_s, lex_s], axis=1)

    X_train_full = weighted_concat(cnn_train, cae_train, lex_train)[:, selected_indices]
    X_val_full = weighted_concat(cnn_val, cae_val, lex_val)[:, selected_indices]

    logger.info(f"Training meta-classifier on {X_train_full.shape} selected feature matrix...")
    meta_clf = build_meta_classifier(cfg["seed"])
    meta_clf.fit(X_train_full, y_train)

    val_acc = meta_clf.score(X_val_full, y_val)
    logger.info(f"Ensemble validation accuracy: {val_acc:.4f}")

    bundle = EnsembleBundle(
        meta_classifier=meta_clf,
        selected_indices=selected_indices,
        cnn_weight=ens_cfg["cnn_weight"],
        cae_weight=ens_cfg["cae_weight"],
        lexical_weight=ens_cfg["lexical_weight"],
        scalers=scalers,
    )
    joblib.dump(bundle, models_dir / "ensemble_bundle.joblib")
    logger.info(f"Saved ensemble bundle -> {models_dir / 'ensemble_bundle.joblib'}")

    # --- INT8 quantisation of the CNN feature extractor ---------------
    if ens_cfg.get("quantize_int8", True):
        logger.info("Quantising CNN feature extractor to INT8 TFLite...")
        sample_tokens = tokenizer.transform(pd.read_csv(processed_dir / "train.csv")["url"].sample(
            n=min(500, len(y_train)), random_state=cfg["seed"]))
        tflite_path = quantize_keras_model_to_int8_tflite(
            feature_extractor, sample_tokens,
            str(models_dir / "multiscale_feature_extractor_int8.tflite"),
        )
        logger.info(f"Quantised model saved -> {tflite_path}")

    # --- optional EWC continual-learning demo ---------------------------
    if args.ewc:
        logger.info("Running optional EWC fine-tuning demo on the CNN classifier...")
        cnn_classifier = tf.keras.models.load_model(models_dir / "multiscale_cnn.keras")
        ewc = EWC(cnn_classifier, lambda_ewc=cfg["ewc"]["lambda_ewc"])

        train_df = pd.read_csv(processed_dir / "train.csv")
        X_tok = tokenizer.transform(train_df["url"])
        y_tok = train_df["label"].values
        ewc.compute_fisher(X_tok, y_tok, num_samples=cfg["ewc"]["fisher_samples"])

        # simulate "new" drifted phishing data using the validation split as a stand-in
        val_df = pd.read_csv(processed_dir / "val.csv")
        X_new = tokenizer.transform(val_df["url"])
        y_new = val_df["label"].values
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
        ewc.ewc_train_step(X_new, y_new, optimizer, batch_size=32, epochs=2)
        cnn_classifier.save(models_dir / "multiscale_cnn_ewc_adapted.keras")
        logger.info("EWC-adapted model saved -> multiscale_cnn_ewc_adapted.keras")

    summary = {"ensemble_val_accuracy": float(val_acc), "n_selected_features": int(len(selected_indices))}
    with open(metrics_dir / "ensemble_training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
