# Phishing URL Detection Using Deep Learning and Feature Extraction Framework

MSc Cyber Security Project — University of the West of Scotland
Student: Diya KC | Supervisor: Dr. Danial Javaheri | Moderator: Dr. Raja Ujjan

## 1. Overview

This repository implements the hybrid phishing URL detection framework described in the
project specification and interim report:

```
Input URL
   │
   ├── Character-level embedding ──► Multi-scale CNN (kernels 3, 5, 7) ──► 384-d deep feature vector
   │
   ├── Benign-trained Convolutional Autoencoder ──► reconstruction-error anomaly score
   │
   └── Fast lexical/statistical features (length, entropy, dots, hyphens, HTTPS, etc.)
                    │
                    ▼
        Genetic-Algorithm feature selection (compact discriminative subset)
                    │
                    ▼
        INT8-quantised ensemble classifier (60% CNN / 25% CAE / 15% lexical)
                    │
                    ▼
          phishing / benign  (demo: synthetic smoke-test data; target: >97% acc, <2% FPR, low-latency inference)
```

Baselines implemented for comparison: **Random Forest, SVM (RBF), a standard DNN, and a
single-branch CNN.**

## 2. Project Layout

```
phishing-url-detection/
├── config/config.yaml            # all hyperparameters & paths in one place
├── data/
│   ├── raw/                      # put PhishTank / OpenPhish / DMOZ / UCI CSVs here
│   ├── external/                 # cached downloads
│   └── processed/                # cleaned, split, tokenised artefacts
├── src/
│   ├── data/                     # acquisition, cleaning, splitting, tokenisation
│   ├── features/                 # lexical/statistical feature engineering
│   ├── models/                   # CNN, CAE, GA, baselines, ensemble, quantisation
│   ├── training/                 # one script per training stage (run in order)
│   ├── evaluation/                # metrics, ablation, latency benchmarking
│   └── utils/                    # seeding, logging, config loader
├── api/main.py                   # FastAPI microservice (single + batch inference)
├── frontend.html                 # Simple browser UI for live URL checking
├── docker/Dockerfile             # containerised deployment
├── tests/                        # pytest unit tests
├── scripts/run_pipeline.sh       # runs the entire pipeline end-to-end
└── results/                      # trained outputs, metrics, and plots
```

## 3. Getting the Data (PhishTank + benign sources)

PhishTank only distributes **phishing** URLs, so a benign corpus is required as well
(exactly as planned in Section 3.4 of the interim report: DMOZ / UCI / Tranco top sites).

1. **PhishTank (phishing):** register a free account at https://phishtank.org/,
   download `online-valid.csv` (or use the API with your app key) and save it to
   `data/raw/phishtank.csv`.
2. **OpenPhish (phishing, optional second source):** save the free feed to
   `data/raw/openphish.txt`.
3. **Benign URLs:** the simplest reliable modern source is the **Tranco top-1M list**
   (https://tranco-list.eu/) — download and save as `data/raw/tranco_benign.csv`
   (two columns: `rank,domain`). The UCI "Phishing Websites" dataset can also be dropped
   into `data/raw/uci_phishing.csv` for cross-dataset validation.
4. If you don't yet have real data, run:
   ```bash
   python src/data/download_data.py --make-sample
   ```
   This generates a small, clearly-labelled **synthetic sample dataset** with the same
   schema, so the entire pipeline (preprocessing → training → evaluation → API) can be
   smoke-tested end-to-end in VS Code before the real datasets arrive.

The loader in `src/data/download_data.py` auto-detects whichever of the files above are
present and merges them, so you can start with the synthetic sample and swap in real
files later with no code changes.

## 4. Quick Start (VS Code)

```bash
# 1. Create environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Get / generate data
python src/data/download_data.py --make-sample     # or drop real CSVs into data/raw/

# 3. Run the full pipeline (preprocess -> features -> baselines -> CNN -> CAE -> GA -> ensemble -> eval)
bash scripts/run_pipeline.sh

# 4. Serve the trained model
uvicorn api.main:app --reload --port 8000
```

Open `frontend.html` in a browser to test URLs against the trained model.

## 5. Running Stages Individually

| Stage | Command | Output |
|---|---|---|
| Preprocess & split | `python src/data/preprocess.py` | `data/processed/{train,val,test}.csv`, vocab |
| Lexical features | `python src/features/lexical_features.py` | `data/processed/*_lexical.csv` |
| Baselines (RF/SVM/DNN) | `python src/training/train_baselines.py` | `saved_models/*.joblib`, `.keras` |
| Single-branch CNN | `python src/training/train_cnn.py --mode single` | `saved_models/single_cnn.keras` |
| Multi-scale CNN | `python src/training/train_cnn.py --mode multiscale` | `saved_models/multiscale_cnn.keras` |
| Convolutional Autoencoder | `python src/training/train_cae.py` | `saved_models/cae.keras` |
| GA feature selection | `python src/training/run_ga_selection.py` | `results/metrics/ga_selected_features.json` |
| Ensemble + INT8 quantisation | `python src/training/train_ensemble.py` | `saved_models/ensemble.tflite` |
| Full evaluation + ablation | `python src/evaluation/evaluate.py` | `results/metrics/*.csv`, ROC/PR curves |
| Latency/throughput benchmark | `python src/evaluation/latency_benchmark.py` | `results/metrics/latency.csv` |

## 6. Evaluation Metrics

Accuracy, Precision, Recall, F1, False Positive Rate, False Negative Rate, ROC-AUC,
PR-AUC and Matthews Correlation Coefficient are computed for every model
(`src/evaluation/metrics.py`), with stratified k-fold cross-validation, cross-dataset
generalisation testing and an ablation study over {CNN, CAE, GA, quantisation}, matching
Section 4.3 of the interim report.

The values in `results/metrics/model_comparison.csv` and `results/metrics/latency.csv`
were generated from the synthetic smoke-test dataset used to verify the pipeline in this
workspace. They are appropriate for a live demo, but for the final MSc submission you
should replace them with results from real PhishTank/Tranco data.

## 7. Deployment Artefacts

- **REST API** (`api/main.py`, FastAPI): `/predict`, `/predict_batch`, `/health`, `/metrics`.
- **Docker**: `docker build -t phishing-detector -f docker/Dockerfile .`
- **Simple frontend**: `frontend.html` — lightweight browser UI for live URL checks.

## 8. Notes on Scope vs. Interim Report

Elastic Weight Consolidation (EWC) for continual/adaptive learning is stubbed in
`src/models/ewc.py` with a working implementation of the Fisher-information penalty, but
wired up as an *optional* fine-tuning stage (`--ewc` flag on `train_ensemble.py`) per the
contingency plan in Section 4.5 of the interim report — core CNN + CAE + GA + quantised
ensemble is the priority deliverable.

## 9. Citation / Academic Integrity

This code is a research artefact for the MSc project defined in the project
specification and interim report shared with the course team. Cite the interim
report and specification when referring to the design; cite the original
PhishTank/OpenPhish/Tranco/UCI sources for the datasets, per Section 3.4 of
the interim report.
