#!/usr/bin/env bash
# End-to-end pipeline: data -> preprocessing -> features -> baselines ->
# CNNs -> CAE -> GA feature selection -> ensemble -> evaluation -> latency.
#
# Usage:
#   bash scripts/run_pipeline.sh            # uses existing data/raw files, or
#                                            # generates a synthetic sample if none found
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=============================================="
echo " Phishing URL Detection -- Full Pipeline Run"
echo "=============================================="

echo "[1/9] Data acquisition..."
python -m src.data.download_data

echo "[2/9] Preprocessing & splitting..."
python -m src.data.preprocess

echo "[3/9] Lexical feature engineering..."
python -m src.features.lexical_features

echo "[4/9] Training baselines (Random Forest, SVM, DNN)..."
python -m src.training.train_baselines

echo "[5/9] Training single-branch CNN..."
python -m src.training.train_cnn --mode single

echo "[6/9] Training multi-scale CNN..."
python -m src.training.train_cnn --mode multiscale

echo "[7/9] Training Convolutional Autoencoder..."
python -m src.training.train_cae

echo "[8/9] Running GA feature selection..."
python -m src.training.run_ga_selection

echo "[9/9] Training final ensemble + INT8 quantisation..."
python -m src.training.train_ensemble

echo "Running full evaluation + ablation study..."
python -m src.evaluation.evaluate

echo "Running latency/throughput benchmark..."
python -m src.evaluation.latency_benchmark

echo "=============================================="
echo " Pipeline complete. See results/metrics and results/figures."
echo "=============================================="
