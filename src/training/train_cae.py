"""
Trains the Convolutional Autoencoder (CAE) on BENIGN URLs only (Sec 2.4 /
3.5). Also calibrates the anomaly-score threshold at the configured
percentile of benign validation reconstruction error, used later for
zero-day flagging and reported in the ablation study.

Run:
    python src/training/train_cae.py
Outputs:
    saved_models/cae.keras
    results/metrics/cae_threshold.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.data.tokenizer import CharTokenizer
from src.models.autoencoder import build_conv_autoencoder, compile_autoencoder, reconstruction_error
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger("train_cae")


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    models_dir = Path(cfg["paths"]["saved_models_dir"])
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    max_len = cfg["data"]["max_url_length"]

    tokenizer = CharTokenizer.load(str(processed_dir / "vocab.json"), max_len)

    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")

    # CAE is trained ONLY on benign (label == 0) URLs
    benign_train = train_df[train_df["label"] == 0]
    benign_val = val_df[val_df["label"] == 0]
    logger.info(f"Training CAE on {len(benign_train)} benign URLs (val: {len(benign_val)})")

    X_train = tokenizer.transform(benign_train["url"])
    X_val = tokenizer.transform(benign_val["url"])

    ae_cfg = cfg["autoencoder"]
    autoencoder = build_conv_autoencoder(
        tokenizer.vocab_size, max_len, cfg["cnn"]["embedding_dim"],
        tuple(ae_cfg["encoder_filters"]), ae_cfg["kernel_size"], ae_cfg["latent_dim"], ae_cfg["dropout"],
    )
    autoencoder = compile_autoencoder(autoencoder, ae_cfg["learning_rate"])
    autoencoder.summary(print_fn=logger.info)

    embedding_layer = autoencoder.get_layer("char_embedding")
    train_targets = embedding_layer(X_train).numpy()
    val_targets = embedding_layer(X_val).numpy()

    callbacks = [tf.keras.callbacks.EarlyStopping(patience=ae_cfg["patience"], restore_best_weights=True)]
    autoencoder.fit(
        X_train, train_targets, validation_data=(X_val, val_targets),
        epochs=ae_cfg["epochs"], batch_size=ae_cfg["batch_size"], callbacks=callbacks, verbose=2,
    )
    autoencoder.save(models_dir / "cae.keras")

    # calibrate anomaly threshold on benign validation reconstruction error
    val_errors = reconstruction_error(autoencoder, embedding_layer, X_val)
    threshold = float(np.percentile(val_errors, ae_cfg["anomaly_percentile_threshold"]))

    with open(metrics_dir / "cae_threshold.json", "w") as f:
        json.dump({
            "threshold": threshold,
            "percentile": ae_cfg["anomaly_percentile_threshold"],
            "val_error_mean": float(val_errors.mean()),
            "val_error_std": float(val_errors.std()),
        }, f, indent=2)
    logger.info(f"CAE saved. Anomaly threshold (p{ae_cfg['anomaly_percentile_threshold']}) = {threshold:.6f}")


if __name__ == "__main__":
    main()
