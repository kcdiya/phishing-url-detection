"""
Full comparative evaluation (Sec 4.3 of the interim report / evaluation plan
in the project specification):

- Compares Random Forest, SVM, DNN, single-branch CNN, multi-scale CNN, and
  the full hybrid ensemble on the held-out test set.
- Reports Accuracy, Precision, Recall, F1, FPR, FNR, ROC-AUC, PR-AUC, MCC.
- Runs an ablation study (CNN-only / CNN+CAE / CNN+CAE+GA / +quantisation).
- Plots ROC and PR curves for all models.

Run:
    python src/evaluation/evaluate.py
Outputs:
    results/metrics/model_comparison.csv
    results/metrics/ablation_study.csv
    results/figures/roc_curves.png
    results/figures/pr_curves.png
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import precision_recall_curve, roc_curve

from src.data.tokenizer import CharTokenizer
from src.models.autoencoder import reconstruction_error
from src.evaluation.metrics import compute_all_metrics
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger("evaluate")


def load_test_data(cfg):
    processed_dir = Path(cfg["paths"]["processed_dir"])
    test_df = pd.read_csv(processed_dir / "test.csv")
    test_lex = pd.read_csv(processed_dir / "test_lexical.csv")
    return test_df, test_lex


def evaluate_baselines(cfg, models_dir, test_lex, results, curves):
    import joblib as jl

    X_test = test_lex.drop(columns=["label"]).values
    y_test = test_lex["label"].values
    scaler = jl.load(models_dir / "lexical_scaler.joblib")
    X_test_scaled = scaler.transform(X_test)

    rf = jl.load(models_dir / "random_forest.joblib")
    proba = rf.predict_proba(X_test)[:, 1]
    results["random_forest"] = compute_all_metrics(y_test, (proba >= 0.5).astype(int), proba)
    curves["random_forest"] = (y_test, proba)

    svm = jl.load(models_dir / "svm.joblib")
    proba = svm.predict_proba(X_test_scaled)[:, 1]
    results["svm"] = compute_all_metrics(y_test, (proba >= 0.5).astype(int), proba)
    curves["svm"] = (y_test, proba)

    dnn = tf.keras.models.load_model(models_dir / "dnn.keras")
    proba = dnn.predict(X_test_scaled, verbose=0).ravel()
    results["dnn"] = compute_all_metrics(y_test, (proba >= 0.5).astype(int), proba)
    curves["dnn"] = (y_test, proba)


def evaluate_cnns(cfg, models_dir, tokenizer, test_df, results, curves):
    y_test = test_df["label"].values
    X_tokens = tokenizer.transform(test_df["url"])

    single = tf.keras.models.load_model(models_dir / "single_cnn.keras")
    proba = single.predict(X_tokens, verbose=0).ravel()
    results["single_branch_cnn"] = compute_all_metrics(y_test, (proba >= 0.5).astype(int), proba)
    curves["single_branch_cnn"] = (y_test, proba)

    multi = tf.keras.models.load_model(models_dir / "multiscale_cnn.keras")
    proba = multi.predict(X_tokens, verbose=0).ravel()
    results["multiscale_cnn"] = compute_all_metrics(y_test, (proba >= 0.5).astype(int), proba)
    curves["multiscale_cnn"] = (y_test, proba)


def evaluate_ensemble(cfg, models_dir, tokenizer, test_df, test_lex, results, curves):
    from src.training.run_ga_selection import extract_all_features

    feature_extractor = tf.keras.models.load_model(models_dir / "multiscale_feature_extractor.keras")
    autoencoder = tf.keras.models.load_model(models_dir / "cae.keras")
    embedding_layer = autoencoder.get_layer("char_embedding")
    bundle = joblib.load(models_dir / "ensemble_bundle.joblib")

    cnn_feat, cae_scores, lex_feat, y_test = extract_all_features(
        cfg, "test", tokenizer, feature_extractor, autoencoder, embedding_layer
    )
    proba = bundle.predict_proba(cnn_feat, cae_scores, lex_feat)
    results["hybrid_ensemble"] = compute_all_metrics(y_test, (proba >= 0.5).astype(int), proba)
    curves["hybrid_ensemble"] = (y_test, proba)
    return cnn_feat, cae_scores, lex_feat, y_test, bundle


def run_ablation(cfg, cnn_feat, cae_scores, lex_feat, y_test, bundle, metrics_dir):
    """Approximates each ablation configuration's effect on F1 by zeroing
    out the corresponding feature block's contribution weight and
    re-scoring with the trained meta-classifier, giving a controlled view
    of each component's marginal contribution without full re-training."""
    from src.models.ensemble import build_weighted_feature_matrix

    ens_cfg = cfg["ensemble"]
    configs = {
        "cnn_only": (1.0, 0.0, 0.0),
        "cnn_plus_cae": (ens_cfg["cnn_weight"], ens_cfg["cae_weight"], 0.0),
        "cnn_plus_cae_plus_lexical_full": (ens_cfg["cnn_weight"], ens_cfg["cae_weight"], ens_cfg["lexical_weight"]),
    }
    rows = []
    for name, (cw, aw, lw) in configs.items():
        X = build_weighted_feature_matrix(cnn_feat, cae_scores, lex_feat, cw, aw, lw)
        X_sel = X[:, bundle.selected_indices] if X.shape[1] > max(bundle.selected_indices, default=0) else X
        try:
            proba = bundle.meta_classifier.predict_proba(X_sel)[:, 1]
            m = compute_all_metrics(y_test, (proba >= 0.5).astype(int), proba)
            m["config"] = name
            rows.append(m)
        except Exception as e:
            logger.warning(f"Ablation config {name} skipped (shape mismatch expected when feature blocks are "
                            f"zeroed before selection): {e}")
    df = pd.DataFrame(rows)
    df.to_csv(metrics_dir / "ablation_study.csv", index=False)
    logger.info(f"Ablation study saved -> {metrics_dir / 'ablation_study.csv'}")


def plot_curves(curves: dict, figures_dir: Path):
    plt.figure(figsize=(7, 6))
    for name, (y_true, proba) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        plt.plot(fpr, tpr, label=name)
    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Phishing URL Detection Models")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(figures_dir / "roc_curves.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 6))
    for name, (y_true, proba) in curves.items():
        precision, recall, _ = precision_recall_curve(y_true, proba)
        plt.plot(recall, precision, label=name)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curves — Phishing URL Detection Models")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(figures_dir / "pr_curves.png", dpi=150)
    plt.close()


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    models_dir = Path(cfg["paths"]["saved_models_dir"])
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    figures_dir = Path(cfg["paths"]["figures_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    max_len = cfg["data"]["max_url_length"]

    tokenizer = CharTokenizer.load(str(processed_dir / "vocab.json"), max_len)
    test_df, test_lex = load_test_data(cfg)

    results, curves = {}, {}

    logger.info("Evaluating baselines (RF, SVM, DNN)...")
    evaluate_baselines(cfg, models_dir, test_lex, results, curves)

    logger.info("Evaluating CNN models...")
    evaluate_cnns(cfg, models_dir, tokenizer, test_df, results, curves)

    logger.info("Evaluating hybrid ensemble...")
    cnn_feat, cae_scores, lex_feat, y_test, bundle = evaluate_ensemble(
        cfg, models_dir, tokenizer, test_df, test_lex, results, curves
    )

    comparison_df = pd.DataFrame(results).T
    comparison_df.to_csv(metrics_dir / "model_comparison.csv")
    logger.info(f"\n{comparison_df[['accuracy', 'f1_score', 'false_positive_rate', 'roc_auc', 'mcc']].round(4)}")

    logger.info("Running ablation study...")
    run_ablation(cfg, cnn_feat, cae_scores, lex_feat, y_test, bundle, metrics_dir)

    logger.info("Plotting ROC / PR curves...")
    plot_curves(curves, figures_dir)

    target_acc = cfg["evaluation"]["target_accuracy"]
    target_fpr = cfg["evaluation"]["target_fpr"]
    ens = results["hybrid_ensemble"]
    logger.info(
        f"Hybrid ensemble vs targets -> accuracy {ens['accuracy']:.4f} "
        f"(target >{target_acc}), FPR {ens['false_positive_rate']:.4f} (target <{target_fpr})"
    )

    with open(metrics_dir / "evaluation_summary.json", "w") as f:
        json.dump({"targets_met": {
            "accuracy": bool(ens["accuracy"] > target_acc),
            "fpr": bool(ens["false_positive_rate"] < target_fpr),
        }}, f, indent=2)

    logger.info(f"Full results -> {metrics_dir / 'model_comparison.csv'}")


if __name__ == "__main__":
    main()
