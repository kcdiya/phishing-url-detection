"""Cross-platform equivalent of run_pipeline.sh, for Windows users running
inside VS Code's integrated terminal.

Usage:
    python scripts/run_pipeline.py
"""
import subprocess
import sys

STEPS = [
    ("Data acquisition", ["python", "-m", "src.data.download_data"]),
    ("Preprocessing & splitting", ["python", "-m", "src.data.preprocess"]),
    ("Lexical feature engineering", ["python", "-m", "src.features.lexical_features"]),
    ("Training baselines", ["python", "-m", "src.training.train_baselines"]),
    ("Training single-branch CNN", ["python", "-m", "src.training.train_cnn", "--mode", "single"]),
    ("Training multi-scale CNN", ["python", "-m", "src.training.train_cnn", "--mode", "multiscale"]),
    ("Training Convolutional Autoencoder", ["python", "-m", "src.training.train_cae"]),
    ("GA feature selection", ["python", "-m", "src.training.run_ga_selection"]),
    ("Training final ensemble + quantisation", ["python", "-m", "src.training.train_ensemble"]),
    ("Full evaluation + ablation study", ["python", "-m", "src.evaluation.evaluate"]),
    ("Latency / throughput benchmark", ["python", "-m", "src.evaluation.latency_benchmark"]),
]


def main():
    print("=" * 60)
    print(" Phishing URL Detection -- Full Pipeline Run")
    print("=" * 60)
    for i, (name, cmd) in enumerate(STEPS, start=1):
        print(f"\n[{i}/{len(STEPS)}] {name}...")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"Step failed: {name}")
            sys.exit(result.returncode)
    print("\nPipeline complete. See results/metrics and results/figures.")


if __name__ == "__main__":
    main()
