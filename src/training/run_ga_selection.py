"""
Extracts CNN deep features + CAE anomaly scores + lexical features for the
training split, builds the weighted concatenated feature matrix, and runs
the Genetic Algorithm to select a compact discriminative subset
(Sec 2.5 / 3.5).

Run:
    python src/training/run_ga_selection.py
Outputs:
    results/metrics/ga_selected_features.json
    results/metrics/ga_fitness_history.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.data.tokenizer import CharTokenizer
from src.models.autoencoder import reconstruction_error
from src.models.ensemble import build_weighted_feature_matrix
from src.models.genetic_algorithm import GAConfig, GeneticFeatureSelector
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger("run_ga_selection")


def extract_all_features(cfg, split: str, tokenizer, feature_extractor, autoencoder, embedding_layer):
    processed_dir = Path(cfg["paths"]["processed_dir"])
    df = pd.read_csv(processed_dir / f"{split}.csv")
    lexical_df = pd.read_csv(processed_dir / f"{split}_lexical.csv")

    X_tokens = tokenizer.transform(df["url"])
    cnn_features = feature_extractor.predict(X_tokens, batch_size=256, verbose=0)
    cae_scores = reconstruction_error(autoencoder, embedding_layer, X_tokens)
    lexical_features = lexical_df.drop(columns=["label"]).values
    y = df["label"].values
    return cnn_features, cae_scores, lexical_features, y


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    models_dir = Path(cfg["paths"]["saved_models_dir"])
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    max_len = cfg["data"]["max_url_length"]
    processed_dir = Path(cfg["paths"]["processed_dir"])

    tokenizer = CharTokenizer.load(str(processed_dir / "vocab.json"), max_len)
    feature_extractor = tf.keras.models.load_model(models_dir / "multiscale_feature_extractor.keras")
    autoencoder = tf.keras.models.load_model(models_dir / "cae.keras")
    embedding_layer = autoencoder.get_layer("char_embedding")

    logger.info("Extracting features for GA selection (train split)...")
    cnn_feat, cae_scores, lex_feat, y = extract_all_features(
        cfg, "train", tokenizer, feature_extractor, autoencoder, embedding_layer
    )

    ens_cfg = cfg["ensemble"]
    X_weighted = build_weighted_feature_matrix(
        cnn_feat, cae_scores, lex_feat, ens_cfg["cnn_weight"], ens_cfg["cae_weight"], ens_cfg["lexical_weight"]
    )
    logger.info(f"Weighted feature matrix shape: {X_weighted.shape}")

    ga_cfg_dict = cfg["genetic_algorithm"]
    ga_config = GAConfig(
        population_size=ga_cfg_dict["population_size"],
        generations=ga_cfg_dict["generations"],
        tournament_k=ga_cfg_dict["tournament_k"],
        mutation_rate=ga_cfg_dict["mutation_rate"],
        lambda_penalty=ga_cfg_dict["lambda_penalty"],
        cv_folds=ga_cfg_dict["cv_folds"],
        seed=cfg["seed"],
    )
    selector = GeneticFeatureSelector(ga_config)

    logger.info(
        f"Running GA: pop={ga_config.population_size}, gens={ga_config.generations} "
        "(this can take a while on the full dataset -- reduce generations/population in "
        "config/config.yaml for a quick smoke test)"
    )
    best_chromosome = selector.fit(X_weighted, y)
    selected = selector.selected_indices()

    logger.info(f"GA selected {len(selected)}/{X_weighted.shape[1]} features, best fitness={selector.best_fitness_:.4f}")

    with open(metrics_dir / "ga_selected_features.json", "w") as f:
        json.dump({
            "selected_indices": selected.tolist(),
            "total_features": int(X_weighted.shape[1]),
            "best_fitness": float(selector.best_fitness_),
            "n_cnn_features": int(cnn_feat.shape[1]),
            "n_cae_features": 1,
            "n_lexical_features": int(lex_feat.shape[1]),
        }, f, indent=2)

    with open(metrics_dir / "ga_fitness_history.json", "w") as f:
        json.dump({"mean_fitness_per_generation": selector.history}, f, indent=2)

    logger.info(f"Saved -> {metrics_dir / 'ga_selected_features.json'}")


if __name__ == "__main__":
    main()
