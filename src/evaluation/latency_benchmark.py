"""
Deployment performance benchmarking (Sec 4.3 of interim report / evaluation
plan of the specification): p50/p95 inference latency, throughput
(URLs/second) and memory footprint, targeting sub-50ms per URL.

Run:
    python src/evaluation/latency_benchmark.py
Outputs:
    results/metrics/latency.csv
"""
from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from src.data.tokenizer import CharTokenizer
from src.models.autoencoder import reconstruction_error
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger("latency_benchmark")


def benchmark_single_url_pipeline(url: str, tokenizer, feature_extractor, autoencoder,
                                    embedding_layer, bundle, lexical_fn):
    tokens = tokenizer.transform([url])
    cnn_feat = feature_extractor.predict(tokens, verbose=0)
    cae_score = reconstruction_error(autoencoder, embedding_layer, tokens)
    lex_feat = np.array([list(lexical_fn(url).values())])
    proba = bundle.predict_proba(cnn_feat, cae_score, lex_feat)
    return proba[0]


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])
    models_dir = Path(cfg["paths"]["saved_models_dir"])
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    max_len = cfg["data"]["max_url_length"]

    from src.features.lexical_features import extract_features as lexical_fn

    tokenizer = CharTokenizer.load(str(processed_dir / "vocab.json"), max_len)
    feature_extractor = tf.keras.models.load_model(models_dir / "multiscale_feature_extractor.keras")
    autoencoder = tf.keras.models.load_model(models_dir / "cae.keras")
    embedding_layer = autoencoder.get_layer("char_embedding")
    bundle = joblib.load(models_dir / "ensemble_bundle.joblib")

    test_df = pd.read_csv(processed_dir / "test.csv")
    n_requests = min(cfg["evaluation"]["latency_num_requests"], len(test_df))
    sample_urls = test_df["url"].sample(n=n_requests, random_state=cfg["seed"]).tolist()

    logger.info(f"Warming up model (JIT / graph tracing)...")
    for url in sample_urls[:5]:
        benchmark_single_url_pipeline(url, tokenizer, feature_extractor, autoencoder, embedding_layer, bundle, lexical_fn)

    logger.info(f"Benchmarking {n_requests} single-URL inference requests...")
    tracemalloc.start()
    latencies_ms = []
    start_all = time.perf_counter()
    for url in sample_urls:
        t0 = time.perf_counter()
        benchmark_single_url_pipeline(url, tokenizer, feature_extractor, autoencoder, embedding_layer, bundle, lexical_fn)
        latencies_ms.append((time.perf_counter() - t0) * 1000)
    total_time = time.perf_counter() - start_all
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    latencies_ms = np.array(latencies_ms)
    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    throughput = n_requests / total_time

    result = {
        "n_requests": n_requests,
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "mean_latency_ms": float(latencies_ms.mean()),
        "throughput_urls_per_sec": throughput,
        "peak_memory_mb": peak / (1024 * 1024),
        "target_latency_ms": cfg["evaluation"]["target_latency_ms"],
        "meets_target": bool(p95 < cfg["evaluation"]["target_latency_ms"]),
    }
    pd.DataFrame([result]).to_csv(metrics_dir / "latency.csv", index=False)
    logger.info(f"Latency benchmark: {result}")
    logger.info(f"Saved -> {metrics_dir / 'latency.csv'}")


if __name__ == "__main__":
    main()
