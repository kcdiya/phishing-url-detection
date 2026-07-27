"""
Trains the character-level CNN(s) (Sec 3.5): a single-branch baseline and
the multi-scale (kernels 3/5/7) hybrid feature-extractor / classifier.

Run:
    python src/training/train_cnn.py --mode single
    python src/training/train_cnn.py --mode multiscale
Outputs:
    saved_models/single_cnn.keras
    saved_models/multiscale_cnn.keras
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import tensorflow as tf

from src.data.tokenizer import CharTokenizer
from src.models.cnn_model import (
    build_multiscale_cnn_classifier,
    build_single_branch_cnn,
    compile_binary_model,
)
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger("train_cnn")


def load_split(processed_dir: Path, split: str):
    return pd.read_csv(processed_dir / f"{split}.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single", "multiscale"], required=True)
    args = parser.parse_args()

    cfg = load_config()
    set_global_seed(cfg["seed"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    models_dir = Path(cfg["paths"]["saved_models_dir"])
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    max_len = cfg["data"]["max_url_length"]

    tokenizer = CharTokenizer.load(str(processed_dir / "vocab.json"), max_len)

    train_df, val_df = load_split(processed_dir, "train"), load_split(processed_dir, "val")
    X_train, y_train = tokenizer.transform(train_df["url"]), train_df["label"].values
    X_val, y_val = tokenizer.transform(val_df["url"]), val_df["label"].values

    cnn_cfg = cfg["cnn"]
    if args.mode == "single":
        model = build_single_branch_cnn(
            tokenizer.vocab_size, max_len, cnn_cfg["embedding_dim"], cnn_cfg["filters"],
            kernel_size=cnn_cfg["kernel_sizes"][1], dropout=cnn_cfg["dropout"], dense_units=cnn_cfg["dense_units"],
        )
        out_name = "single_cnn"
    else:
        model = build_multiscale_cnn_classifier(
            tokenizer.vocab_size, max_len, cnn_cfg["embedding_dim"], cnn_cfg["filters"],
            tuple(cnn_cfg["kernel_sizes"]), cnn_cfg["dropout"], cnn_cfg["dense_units"],
        )
        out_name = "multiscale_cnn"

    model = compile_binary_model(model, cnn_cfg["learning_rate"])
    model.summary(print_fn=logger.info)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=cnn_cfg["patience"], restore_best_weights=True, monitor="val_auc", mode="max"),
        tf.keras.callbacks.ModelCheckpoint(str(models_dir / f"{out_name}_best.keras"), save_best_only=True, monitor="val_auc", mode="max"),
    ]

    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=cnn_cfg["epochs"], batch_size=cnn_cfg["batch_size"],
        callbacks=callbacks, verbose=2,
    )

    model.save(models_dir / f"{out_name}.keras")
    if args.mode == "multiscale":
        model.feature_extractor.save(models_dir / "multiscale_feature_extractor.keras")

    best_val_auc = max(history.history["val_auc"])
    summary = {"mode": args.mode, "best_val_auc": float(best_val_auc), "epochs_ran": len(history.history["loss"])}
    with open(metrics_dir / f"{out_name}_training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved {out_name} | best val AUC = {best_val_auc:.4f}")


if __name__ == "__main__":
    main()
